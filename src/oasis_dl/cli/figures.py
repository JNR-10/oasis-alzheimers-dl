"""Draw the results figures from recorded runs.

``make figures``
``python -m oasis_dl.cli.figures --runs experiments/final --out results/figures``

Like ``oasis_dl.cli.report``, this reads only what runs wrote: each run's
``results.json``, ``history.csv`` and ``artifacts/test_predictions.csv``. No model is
loaded and no partition is read, so drawing the figures again never touches test.

Writes three PNGs:

- ``roc_auc_by_arm.png``: test ROC-AUC per arm, one dot per seed and a bar at the mean,
  per visit and per subject side by side (docs/protocol/evaluation.md).
- ``roc_curves.png``: test ROC curves per visit, one panel per arm, one line per seed.
- ``validation_curves.png``: validation ROC-AUC by epoch, one panel per arm.

Each is also saved as a PDF beside the PNG, for documents that need vector figures.

``roc_curves.png`` needs every run's test predictions. If any run lacks them, that
figure is skipped with a log line and an existing ``roc_curves.png`` is left exactly as
it was, never redrawn from a subset (protocol amendment of 2026-12-13): the predictions
for B1 seed 3, PA and PB were lost with the training machine, and re-creating them would
read test again.

The images hold no subject identifiers, so they can go on slides. If any run came from
a dirty checkout, every figure says so in its title (ADR-0008).
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from oasis_dl.evaluation.reporting import RunRecord, collect_runs, results_table
from oasis_dl.training.loop import ARTIFACTS_DIRNAME, HISTORY_FILENAME

log = logging.getLogger(__name__)

DEFAULT_RUNS = Path("experiments/final")
DEFAULT_OUT = Path("results/figures")
PREDICTIONS_FILENAME = "test_predictions.csv"

# Colour follows the arm, never its position in a figure, so an arm keeps its colour
# when another is missing. Categorical slots 1-5 of the dataviz reference palette,
# checked for colour-vision deficiency; every figure also names arms in a legend or
# panel title, so colour is never the only cue.
ARM_ORDER = ("B1", "PA", "PB", "B2", "B3")
ARM_COLOURS = {
    "B1": "#2a78d6",
    "PA": "#eb6834",
    "PB": "#1baf7a",
    "B2": "#eda100",
    "B3": "#e87ba4",
}
FALLBACK_COLOUR = "#52514e"
TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
DIRTY_NOTE = "includes runs from a dirty checkout: not reportable (ADR-0008)"


def _arm_key(arm: str) -> tuple[int, str]:
    return (ARM_ORDER.index(arm) if arm in ARM_ORDER else len(ARM_ORDER), arm)


def _colour(arm: str) -> str:
    return ARM_COLOURS.get(arm, FALLBACK_COLOUR)


def _by_arm(records: Sequence[RunRecord]) -> dict[str, list[RunRecord]]:
    grouped: dict[str, list[RunRecord]] = {}
    for record in records:
        grouped.setdefault(record.arm, []).append(record)
    return {arm: grouped[arm] for arm in sorted(grouped, key=_arm_key)}


def _read_predictions(run_dir: Path) -> tuple[list[int], list[float]]:
    path = run_dir / ARTIFACTS_DIRNAME / PREDICTIONS_FILENAME
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [int(row["label"]) for row in rows], [float(row["score"]) for row in rows]


def _read_history(run_dir: Path) -> tuple[list[float], list[float]]:
    with (run_dir / HISTORY_FILENAME).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return [float(row["epoch"]) for row in rows], [float(row["val_roc_auc"]) for row in rows]


def _save(figure: Any, path: Path) -> Path:
    """Write ``path`` (PNG) and a vector PDF beside it; return the PNG path."""
    figure.savefig(path, dpi=200, facecolor=SURFACE)
    figure.savefig(path.with_suffix(".pdf"), facecolor=SURFACE)
    return path


def _style(axis: Any) -> None:
    axis.set_facecolor(SURFACE)
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(MUTED)
    axis.tick_params(colors=MUTED, labelcolor=TEXT)


def _title(figure: Any, text: str, dirty: bool) -> None:
    figure.suptitle(text + (f"\n{DIRTY_NOTE}" if dirty else ""), color=TEXT, fontsize=12)


def _auc_by_arm(grouped: dict[str, list[RunRecord]], dirty: bool, out: Path) -> Path:
    import matplotlib.pyplot as plt

    panels = [("roc_auc", "Per visit"), ("per_subject_roc_auc", "Per subject")]
    figure, axes = plt.subplots(1, len(panels), figsize=(10, 4.2), sharey=True)
    figure.patch.set_facecolor(SURFACE)
    for axis, (metric, label) in zip(axes, panels, strict=True):
        _style(axis)
        for position, (arm, records) in enumerate(grouped.items()):
            points = [r.metrics[metric] for r in records if metric in r.metrics]
            if not points:
                continue
            mean = sum(points) / len(points)
            axis.bar(position, mean, width=0.55, color=_colour(arm), alpha=0.35, label=arm)
            axis.scatter(
                [position] * len(points),
                points,
                s=64,
                color=_colour(arm),
                edgecolors=SURFACE,
                linewidths=2,
                zorder=3,
            )
            # At the foot of the bar, clear of the seed dots near its top.
            axis.text(position, 0.04, f"mean {mean:.3f}", ha="center", color=TEXT, fontsize=9)
        axis.set_xticks(range(len(grouped)), list(grouped))
        axis.set_ylim(0.0, 1.0)
        axis.axhline(0.5, color=MUTED, linewidth=1, linestyle="--")
        axis.set_title(label, color=TEXT, fontsize=11)
    axes[0].set_ylabel("Test ROC-AUC (dots: seeds, bar: mean)", color=TEXT)
    _title(figure, "Test ROC-AUC by arm (dashed line: chance)", dirty)
    figure.tight_layout()
    path = _save(figure, out / "roc_auc_by_arm.png")
    plt.close(figure)
    return path


def _roc_curves(grouped: dict[str, list[RunRecord]], dirty: bool, out: Path) -> Path:
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    figure, axes = plt.subplots(
        1, len(grouped), figsize=(4 * len(grouped), 4.2), sharey=True, squeeze=False
    )
    figure.patch.set_facecolor(SURFACE)
    for axis, (arm, records) in zip(axes[0], grouped.items(), strict=True):
        _style(axis)
        axis.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
        for record in records:
            labels, scores = _read_predictions(record.run_dir)
            fpr, tpr, _ = roc_curve(labels, scores)
            axis.plot(fpr, tpr, color=_colour(arm), linewidth=2, alpha=0.8)
        aucs = [r.metrics["roc_auc"] for r in records]
        axis.set_title(
            f"{arm}: mean ROC-AUC {sum(aucs) / len(aucs):.3f} ({len(records)} seeds)",
            color=TEXT,
            fontsize=10,
        )
        axis.set_xlabel("False positive rate", color=TEXT)
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
    axes[0][0].set_ylabel("True positive rate", color=TEXT)
    _title(figure, "Test ROC curves per visit, one line per seed (dashed line: chance)", dirty)
    figure.tight_layout()
    path = _save(figure, out / "roc_curves.png")
    plt.close(figure)
    return path


def _validation_curves(grouped: dict[str, list[RunRecord]], dirty: bool, out: Path) -> Path:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        1, len(grouped), figsize=(4 * len(grouped), 4.2), sharey=True, squeeze=False
    )
    figure.patch.set_facecolor(SURFACE)
    for axis, (arm, records) in zip(axes[0], grouped.items(), strict=True):
        _style(axis)
        for record in records:
            epochs, values = _read_history(record.run_dir)
            axis.plot(epochs, values, color=_colour(arm), linewidth=2, alpha=0.8)
        axis.set_title(f"{arm} ({len(records)} seeds)", color=TEXT, fontsize=10)
        axis.set_xlabel("Epoch", color=TEXT)
        axis.set_ylim(0, 1)
    axes[0][0].set_ylabel("Validation ROC-AUC", color=TEXT)
    _title(figure, "Validation ROC-AUC during training, one line per seed", dirty)
    figure.tight_layout()
    path = _save(figure, out / "validation_curves.png")
    plt.close(figure)
    return path


def draw_figures(runs: Path, out: Path) -> list[Path]:
    """Draw every figure from the evaluated runs under ``runs``; return the PNGs written.

    ``roc_curves.png`` is drawn only when every run has its test predictions; otherwise
    it is skipped and not returned, and any existing copy is left untouched.

    Raises:
        ValueError: If there are no evaluated runs, or arms were evaluated on different
            numbers of subjects (the same check the results table makes).
    """
    import matplotlib

    matplotlib.use("Agg")

    records = collect_runs(runs)
    # Same refusals as the table: nothing to draw, or arms measured on different cohorts.
    table = results_table(records)
    dirty = bool(table["dirty"].any())
    grouped = _by_arm(records)
    out.mkdir(parents=True, exist_ok=True)
    written = [_auc_by_arm(grouped, dirty, out)]
    without = [
        r for r in records if not (r.run_dir / ARTIFACTS_DIRNAME / PREDICTIONS_FILENAME).exists()
    ]
    if without:
        names = ", ".join(
            f"{r.arm} seed{r.seed}"
            for r in sorted(without, key=lambda r: (_arm_key(r.arm), r.seed))
        )
        log.info(
            "skipping roc_curves.png: %d of %d runs have no test predictions (%s); "
            "any existing roc_curves.png is left as it is",
            len(without),
            len(records),
            names,
        )
    else:
        written.append(_roc_curves(grouped, dirty, out))
    written.append(_validation_curves(grouped, dirty, out))
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--runs",
        type=Path,
        default=DEFAULT_RUNS,
        help=f"evaluated runs, searched recursively (default: {DEFAULT_RUNS})",
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help=f"output folder (default: {DEFAULT_OUT})"
    )
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        paths = draw_figures(arguments.runs, arguments.out)
    except ValueError as error:
        log.error("%s", error)
        return 1
    for path in paths:
        log.info("wrote %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
