"""The whole sweep on synthetic data: tune, final seeds, evaluate, report, figures.

Every training and evaluation is a real ``python -m`` subprocess, as on the GPU
machine. Only synthetic data is used; no OASIS access is required or attempted.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from tests.integration.test_cli_train_evaluate import SHAPE, _write_synthetic_manifest

from oasis_dl.cli import figures, report, sweep

SPEC = """
tuning_seed: 42
final_seeds: [1, 2]
arms:
  - name: PA
    experiment: proposed_a_longitudinal
    grid:
      training.learning_rate: [1.0e-3, 1.0e-2]
  - name: PB
    experiment: proposed_b_anatomy
    inherit: PA
    grid:
      training.anatomy_weight: [0.1, 0.3]
"""


@pytest.mark.slow
def test_tune_then_final_then_evaluate_then_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "manifest.csv"
    sidecar = tmp_path / "anatomy_targets_train.json"
    _write_synthetic_manifest(manifest, tmp_path / "cohort", anatomy_sidecar=sidecar)
    spec = tmp_path / "sweep.yaml"
    spec.write_text(SPEC)
    runs = tmp_path / "experiments"

    commands: list[list[str]] = []
    real_run: Callable[..., Any] = subprocess.run

    def recording_run(command: list[str], *args: Any, **kwargs: Any) -> Any:
        if "-m" in command:
            commands.append(command)
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(sweep.subprocess, "run", recording_run)

    overrides = [
        "encoder=resnet18",
        f"data.manifest_path={manifest}",
        f"data.anatomy_sidecar_path={sidecar}",
        f"data.volume_shape=[{SHAPE[0]},{SHAPE[1]},{SHAPE[2]}]",
        "data.max_sequence_length=2",
        "training.max_epochs=2",
        "training.batch_size=2",
        "training.accumulate_grad_batches=1",
        "training.mixed_precision=false",
        "training.num_workers=0",
        "training.early_stopping_patience=10",
    ]

    def run(*args: str) -> int:
        flags = [f"--override={value}" for value in overrides]
        return sweep.main(
            [*args, "--spec", str(spec), "--runs", str(runs), "--allow-dirty", *flags]
        )

    # Tuning: four candidates, each chosen on validation only.
    assert run("tune") == 0
    assert len(commands) == 4
    selection = json.loads((runs / "tuning" / "selection.json").read_text())["arms"]
    for arm in ("PA", "PB"):
        scores = {c["label"]: c["validation_roc_auc"] for c in selection[arm]["candidates"]}
        assert selection[arm]["label"] == max(scores, key=lambda label: scores[label])
    # PB starts from PA's chosen learning rate and tunes only lambda.
    pa_rate = selection["PA"]["overrides"]["training.learning_rate"]
    assert all(
        c["overrides"]["training.learning_rate"] == pa_rate for c in selection["PB"]["candidates"]
    )

    # A second tune trains nothing: every candidate is already complete.
    assert run("tune") == 0
    assert len(commands) == 4

    # Test cannot be read before the final runs exist.
    assert run("evaluate", "--tuning-complete") == 1
    assert len(commands) == 4

    assert run("final") == 0
    assert len(commands) == 8
    for arm in ("PA", "PB"):
        for seed in (1, 2):
            record = json.loads(
                (runs / "final" / arm / f"seed{seed}" / "sweep_run.json").read_text()
            )
            assert record["completed"] and record["seed"] == seed
            assert record["overrides"] == selection[arm]["overrides"]

    assert run("evaluate") == 1  # without --tuning-complete
    assert run("evaluate", "--tuning-complete") == 0
    assert len(commands) == 12
    assert all("oasis_dl.cli.evaluate" in command for command in commands[8:])
    assert len(list((runs / "final").rglob("results.json"))) == 4
    # Tuning candidates are never evaluated on test.
    assert not list((runs / "tuning").rglob("results.json"))

    # A second evaluate reads test for nothing: every run already has its result.
    assert run("evaluate", "--tuning-complete") == 0
    assert len(commands) == 12

    stem = tmp_path / "tables" / "results"
    assert report.main(["--runs", str(runs / "final"), "--out", str(stem)]) == 0
    table = pd.read_csv(stem.with_suffix(".csv"))
    assert set(table["arm"]) == {"PA", "PB"}
    assert set(table["n_seeds"]) == {2}

    written = figures.draw_figures(runs / "final", tmp_path / "figures")
    assert [path.name for path in written] == [
        "roc_auc_by_arm.png",
        "roc_curves.png",
        "validation_curves.png",
    ]
    assert all(path.stat().st_size > 0 for path in written)
