"""``cli.train`` and ``cli.evaluate`` driven exactly as a person would run them: as
``python -m`` subprocesses reading a manifest, not as library calls.

:mod:`tests.integration.test_arms_train_on_synthetic` already proves the underlying
wiring (partitions, the loop, metrics, bootstrap) at the library level; what is new
here, and untested anywhere else, is the Hydra layer on top of it — that the manifest
on disk becomes the right train/val/test sequences, that the config reaches the right
Hydra run directory (``hydra.job.chdir: false`` means that is not ``cwd``), and that a
checkpoint written by one subprocess is readable by a second one. Only synthetic data
is used; no OASIS access is required or attempted.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from oasis_dl.data.cohort import build_sequences
from oasis_dl.data.manifest import write_manifest
from oasis_dl.data.splits import partition_subjects, subject_label
from oasis_dl.data.synthetic import SyntheticCohort, SyntheticCohortSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
SHAPE = (8, 8, 8)


def _write_synthetic_manifest(manifest_path: Path, cohort_root: Path) -> None:
    """A manifest shaped exactly like ``build_cohort``'s output, over a synthetic
    cohort instead of OASIS-3 — so ``cli.train``/``cli.evaluate`` read it identically."""
    cohort = SyntheticCohort(
        root=cohort_root,
        spec=SyntheticCohortSpec(
            n_subjects=20,
            max_visits=2,
            impaired_fraction=0.4,
            unlabeled_fraction=0.0,
            volume_shape=SHAPE,
            anatomy_target_names=(),
            seed=2026,
        ),
    ).generate()

    visits = cohort.visits()
    sequences = build_sequences(visits, max_length=2)
    labels = {
        subject: subject_label([s for s in sequences if s.subject_id == subject])
        for subject in {s.subject_id for s in sequences}
    }
    assignment = partition_subjects(labels, ratios=(0.50, 0.25, 0.25), seed=11)

    rows = []
    for visit in visits:
        rows.append(
            {
                "subject_id": str(visit.subject_id),
                "session_id": str(visit.session_id),
                "partition": assignment[visit.subject_id].value,
                "days_from_entry": visit.days_from_entry,
                "scan_path": str(visit.scan_path),
                "label": "" if visit.label is None else int(visit.label),
                "is_target_visit": visit.label is not None,
                "exclusion_reason": "",
            }
        )
    write_manifest(pd.DataFrame(rows), manifest_path)


def _run_module(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )


@pytest.mark.slow
class TestTrainAndEvaluateThroughTheCli:
    def test_a_full_train_then_evaluate_cycle_on_synthetic_data(self, tmp_path: Path) -> None:
        manifest_path = tmp_path / "manifest.csv"
        _write_synthetic_manifest(manifest_path, tmp_path / "cohort")

        run_dir = tmp_path / "experiments" / "baseline_single_scan" / "run1"
        train_overrides = [
            "oasis_dl.cli.train",
            "experiment=baseline_single_scan",
            "encoder=resnet18",
            f"data.manifest_path={manifest_path}",
            f"data.volume_shape=[{SHAPE[0]},{SHAPE[1]},{SHAPE[2]}]",
            "data.max_sequence_length=2",
            "training.max_epochs=2",
            "training.batch_size=2",
            "training.accumulate_grad_batches=1",
            "training.mixed_precision=false",
            "training.num_workers=0",
            "training.early_stopping_patience=10",
            f"hydra.run.dir={run_dir}",
        ]
        train_result = _run_module(*train_overrides)
        assert train_result.returncode == 0, train_result.stderr

        assert (run_dir / "best.pt").exists()
        assert (run_dir / "artifacts" / "last.pt").exists()
        assert (run_dir / "provenance.json").exists()
        assert (run_dir / "history.csv").exists()
        provenance = json.loads((run_dir / "provenance.json").read_text())
        assert provenance["experiment"] == "baseline_single_scan"
        assert provenance["manifest_path"] == str(manifest_path)

        eval_run_dir = tmp_path / "experiments" / "baseline_single_scan" / "eval1"
        evaluate_overrides = [
            "oasis_dl.cli.evaluate",
            "experiment=baseline_single_scan",
            "encoder=resnet18",
            f"data.manifest_path={manifest_path}",
            f"data.volume_shape=[{SHAPE[0]},{SHAPE[1]},{SHAPE[2]}]",
            "data.max_sequence_length=2",
            "training.batch_size=2",
            f"evaluation.checkpoint_path={run_dir / 'best.pt'}",
            "evaluation.n_resamples=20",
            f"hydra.run.dir={eval_run_dir}",
        ]
        evaluate_result = _run_module(*evaluate_overrides)
        assert evaluate_result.returncode == 0, evaluate_result.stderr

        # write_run_results writes beside the checkpoint it evaluated, not into the
        # evaluate subprocess's own Hydra run dir — that is what lets collect_runs find
        # one provenance.json and one results.json together per run.
        results = json.loads((run_dir / "results.json").read_text())
        assert results["arm"] == "B1"
        assert results["partition"] == "test"
        assert "roc_auc" in results["metrics"]
        assert "roc_auc" in results["intervals"]

        per_subject = json.loads(
            (run_dir / "artifacts" / "per_subject" / "results.json").read_text()
        )
        assert per_subject["partition"] == "test_per_subject"
