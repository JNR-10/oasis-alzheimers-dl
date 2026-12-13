"""Figures from recorded runs: ``oasis_dl.cli.figures``.

The case that matters (protocol amendment of 2026-12-13): the test predictions for B1
seed 3, PA and PB were lost, and re-creating them would read test again. A committed
``roc_curves.png`` drawn from all of them must not be redrawn from a subset or
overwritten. The figures that need only ``results.json`` and the history still draw.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from oasis_dl.cli import figures

LABELS = [0, 0, 1, 1]
SCORES = [0.1, 0.4, 0.35, 0.8]


def _write_run(root: Path, arm: str, seed: int, *, predictions: bool = True) -> None:
    run_dir = root / arm / f"seed{seed}"
    (run_dir / "artifacts").mkdir(parents=True)
    (run_dir / "provenance.json").write_text(
        json.dumps(
            {
                "experiment": arm,
                "git_commit": "a" * 40,
                "git_dirty": False,
                "seed": seed,
            }
        )
    )
    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "arm": arm,
                "partition": "test",
                "n_subjects": 4,
                "n_visits": 4,
                "metrics": {"roc_auc": 0.75},
                "intervals": {},
            }
        )
    )
    with (run_dir / "history.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "val_roc_auc"])
        writer.writerows([(1, 0.6), (2, 0.7)])
    if predictions:
        with (run_dir / "artifacts" / "test_predictions.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["subject_id", "label", "score"])
            writer.writerows(zip(["s1", "s2", "s3", "s4"], LABELS, SCORES, strict=True))


def test_every_figure_is_drawn_when_every_run_has_predictions(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for arm in ("B1", "B2"):
        _write_run(runs, arm, 1)
    out = tmp_path / "figures"
    written = figures.draw_figures(runs, out)
    assert [p.name for p in written] == [
        "roc_auc_by_arm.png",
        "roc_curves.png",
        "validation_curves.png",
    ]
    for path in written:
        assert path.stat().st_size > 0
        assert path.with_suffix(".pdf").stat().st_size > 0


def test_missing_predictions_skip_the_roc_figure_and_leave_the_old_one(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    runs = tmp_path / "runs"
    _write_run(runs, "B1", 1)
    _write_run(runs, "B1", 3, predictions=False)
    _write_run(runs, "B2", 1)
    out = tmp_path / "figures"
    out.mkdir()
    committed = b"the committed roc_curves.png"
    (out / "roc_curves.png").write_bytes(committed)

    with caplog.at_level("INFO", logger=figures.__name__):
        written = figures.draw_figures(runs, out)

    assert [p.name for p in written] == ["roc_auc_by_arm.png", "validation_curves.png"]
    assert (out / "roc_curves.png").read_bytes() == committed
    assert not (out / "roc_curves.pdf").exists()
    assert "skipping roc_curves.png" in caplog.text
    assert "B1 seed3" in caplog.text
