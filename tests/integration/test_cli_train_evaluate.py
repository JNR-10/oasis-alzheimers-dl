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


PB_TARGETS = (
    "hippocampus_left_mm3",
    "hippocampus_right_mm3",
    "lateral_ventricle_left_mm3",
    "lateral_ventricle_right_mm3",
    "total_gray_matter_mm3",
)


def _write_synthetic_manifest(
    manifest_path: Path, cohort_root: Path, anatomy_sidecar: Path | None = None
) -> None:
    """A manifest shaped exactly like ``build_cohort``'s output, over a synthetic
    cohort instead of OASIS-3 — so ``cli.train``/``cli.evaluate`` read it identically.

    With ``anatomy_sidecar``, also writes the targets in ``build_anatomy``'s sidecar
    format, plus one target PB does not use, as the real sidecar carries."""
    cohort = SyntheticCohort(
        root=cohort_root,
        spec=SyntheticCohortSpec(
            n_subjects=20,
            max_visits=2,
            impaired_fraction=0.4,
            unlabeled_fraction=0.0,
            volume_shape=SHAPE,
            anatomy_target_names=PB_TARGETS if anatomy_sidecar else (),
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

    if anatomy_sidecar is not None:
        targets = {
            str(visit.session_id): {**visit.anatomy_targets, "csf_to_brain_ratio": 0.2}
            for visit in visits
            if visit.anatomy_targets
        }
        anatomy_sidecar.write_text(json.dumps({"targets_by_session": targets}))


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
        # Both aggregations in the one record collect_runs reads.
        assert "roc_auc" in results["per_subject_metrics"]
        assert "roc_auc" in results["per_subject_intervals"]
        assert "evaluation_dirty" in results

        # Predictions carry subject IDs, so they live in the gitignored artifacts/.
        predictions = pd.read_csv(run_dir / "artifacts" / "test_predictions.csv")
        assert list(predictions.columns) == ["subject_id", "label", "score"]
        assert len(predictions) == results["n_visits"]

        # Control 3: the test partition is read once per arm.
        again = _run_module(*evaluate_overrides[:-1], f"hydra.run.dir={eval_run_dir}2")
        assert again.returncode != 0
        assert "already exists" in again.stderr

    def test_arm_b2_fits_its_patches_on_train_and_evaluate_restores_them(
        self, tmp_path: Path
    ) -> None:
        """B2's patch selection reads labels, so cli.train fits it on the training
        partition and records it; cli.evaluate must restore it from best.pt, since a
        refit would need labels it is not allowed to read before scoring."""
        manifest_path = tmp_path / "manifest.csv"
        _write_synthetic_manifest(manifest_path, tmp_path / "cohort")
        run_dir = tmp_path / "experiments" / "sota_3dsctf" / "run1"
        shared = [
            "experiment=sota_3dsctf",
            f"data.manifest_path={manifest_path}",
            f"data.volume_shape=[{SHAPE[0]},{SHAPE[1]},{SHAPE[2]}]",
            "data.max_sequence_length=2",
            "model.patch_size=4",
            "model.patch_stride=2",
            "model.n_patches=4",
            "model.embedding_dim=8",
            "model.n_heads=2",
            "model.n_transformer_layers=1",
            "training.batch_size=2",
        ]
        train_result = _run_module(
            "oasis_dl.cli.train",
            *shared,
            "training.max_epochs=2",
            "training.accumulate_grad_batches=1",
            "training.mixed_precision=false",
            "training.num_workers=0",
            f"hydra.run.dir={run_dir}",
        )
        assert train_result.returncode == 0, train_result.stderr

        selection = json.loads((run_dir / "patch_selection.json").read_text())
        assert selection["fitted_on"] == "train partition target visits"
        assert len(selection["origins_voxel"]) == 4
        manifest = pd.read_csv(manifest_path)
        train_targets = manifest[(manifest["partition"] == "train") & manifest["is_target_visit"]]
        assert selection["n_sequences"] == len(train_targets)
        # Coordinates only: nothing in the record names a subject or session.
        recorded = json.dumps(selection)
        identifiers = set(manifest["subject_id"]) | set(manifest["session_id"])
        assert not any(identifier in recorded for identifier in identifiers)

        eval_result = _run_module(
            "oasis_dl.cli.evaluate",
            *shared,
            f"evaluation.checkpoint_path={run_dir / 'best.pt'}",
            "evaluation.n_resamples=20",
            f"hydra.run.dir={tmp_path / 'eval1'}",
        )
        assert eval_result.returncode == 0, eval_result.stderr
        results = json.loads((run_dir / "results.json").read_text())
        assert results["arm"] == "B2"
        assert "roc_auc" in results["metrics"]

    def test_arm_pb_trains_through_the_cli_with_its_anatomy_targets(self, tmp_path: Path) -> None:
        manifest_path = tmp_path / "manifest.csv"
        sidecar = tmp_path / "anatomy_targets_train.json"
        _write_synthetic_manifest(manifest_path, tmp_path / "cohort", anatomy_sidecar=sidecar)
        run_dir = tmp_path / "experiments" / "proposed_b_anatomy" / "run1"
        overrides = [
            "oasis_dl.cli.train",
            "experiment=proposed_b_anatomy",
            "encoder=resnet18",
            f"data.manifest_path={manifest_path}",
            f"data.volume_shape=[{SHAPE[0]},{SHAPE[1]},{SHAPE[2]}]",
            "data.max_sequence_length=2",
            "training.max_epochs=1",
            "training.batch_size=2",
            "training.accumulate_grad_batches=1",
            "training.mixed_precision=false",
            "training.num_workers=0",
            f"hydra.run.dir={run_dir}",
        ]

        missing = _run_module(*overrides, f"data.anatomy_sidecar_path={tmp_path / 'none.json'}")
        assert missing.returncode != 0
        assert "anatomy sidecar not found" in missing.stderr

        result = _run_module(*overrides, f"data.anatomy_sidecar_path={sidecar}")
        assert result.returncode == 0, result.stderr
        assert (run_dir / "best.pt").exists()
        history = pd.read_csv(run_dir / "history.csv")
        # The auxiliary loss actually ran: PB is not silently training as PA.
        assert (history["train_anatomy"] > 0).all()

    def test_a_resume_with_a_changed_model_is_refused(self, tmp_path: Path) -> None:
        manifest_path = tmp_path / "manifest.csv"
        _write_synthetic_manifest(manifest_path, tmp_path / "cohort")
        run_dir = tmp_path / "experiments" / "baseline_single_scan" / "run1"
        overrides = [
            "oasis_dl.cli.train",
            "experiment=baseline_single_scan",
            "encoder=resnet18",
            f"data.manifest_path={manifest_path}",
            f"data.volume_shape=[{SHAPE[0]},{SHAPE[1]},{SHAPE[2]}]",
            "data.max_sequence_length=2",
            "training.max_epochs=1",
            "training.batch_size=2",
            "training.accumulate_grad_batches=1",
            "training.mixed_precision=false",
            "training.num_workers=0",
            f"hydra.run.dir={run_dir}",
        ]
        assert _run_module(*overrides).returncode == 0

        changed = _run_module(
            *overrides, "training.resume=true", "model.classification_head.dropout=0.9"
        )
        assert changed.returncode != 0
        assert "model.classification_head.dropout" in changed.stderr

        same = _run_module(*overrides, "training.resume=true")
        assert same.returncode == 0, same.stderr
