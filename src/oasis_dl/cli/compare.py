"""Paired comparison of arms on the test partition, from recorded runs.

``make compare``
``python -m oasis_dl.cli.compare --runs experiments/final``
``python -m oasis_dl.cli.compare --pairs B1:B2 --seeds 1 2 --out experiments/final/paired_differences_b1_b2``

For each pair of arms and each seed both arms ran, the two runs' test predictions are
matched visit by visit and the ROC-AUC difference is bootstrapped over subjects, both
models scored on the same draw (:func:`~oasis_dl.evaluation.bootstrap.bootstrap_auc_difference`).
This is the interval the protocol needs to say how large a difference the test set
could have detected; each run's own interval cannot be subtracted to get it.

Like ``oasis_dl.cli.report``, it reads only what runs wrote: ``results.json`` and
``artifacts/test_predictions.csv``. No model is loaded and the test partition is not
read again. The tables it writes hold numbers only, no subject identifiers, so they are
written beside the run records to be committed: the predictions they come from stay on
the training machine and are deleted with the data, so the table cannot be rebuilt
later.

"Detectable" in the table is the smallest true difference this test set would find with
80% power at a two-sided 5% level, under a normal approximation taken from the interval
width: ``(1.96 + 0.84) * (upper - lower) / (2 * 1.96)``. It counts test-sampling variance
only, not how much results move between training seeds, so it is a lower bound on the
gap the protocol's "beyond run-to-run spread" rule could detect.
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

from oasis_dl.evaluation.bootstrap import DEFAULT_RESAMPLES, bootstrap_auc_difference
from oasis_dl.evaluation.reporting import RunRecord, collect_runs
from oasis_dl.training.loop import ARTIFACTS_DIRNAME

log = logging.getLogger(__name__)

DEFAULT_RUNS = Path("experiments/final")
DEFAULT_OUT = Path("experiments/final/paired_differences")
DEFAULT_PAIRS = ("B1:PA", "PA:PB")
PREDICTIONS_FILENAME = "test_predictions.csv"
LEVEL = 0.95
POWER = 0.80
Z_LEVEL = NormalDist().inv_cdf(1 - (1 - LEVEL) / 2)
Z_POWER = NormalDist().inv_cdf(POWER)


@dataclass(frozen=True)
class PairedDifference:
    """ROC-AUC(second) - ROC-AUC(first) on one training seed's shared test visits.

    ``seed`` is the training seed both runs share; ``dirty`` is whether either run came
    from a dirty checkout.
    """

    first: str
    second: str
    seed: int
    dirty: bool
    difference: float
    lower: float
    upper: float
    n_resamples: int

    @property
    def detectable(self) -> float:
        """Smallest difference found with ``POWER`` power, from the interval width.

        Test-sampling variance only: it ignores how much a result moves between training
        seeds, so the gap detectable beyond run-to-run spread is larger. A lower bound.
        """
        return (Z_LEVEL + Z_POWER) * (self.upper - self.lower) / (2 * Z_LEVEL)


def _read_predictions(run_dir: Path) -> tuple[list[str], list[int], list[float]]:
    path = run_dir / ARTIFACTS_DIRNAME / PREDICTIONS_FILENAME
    if not path.exists():
        raise ValueError(
            f"no test predictions at {path}. They are kept only on the machine that "
            "evaluated the run; run this there."
        )
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return (
        [row["subject_id"] for row in rows],
        [int(row["label"]) for row in rows],
        [float(row["score"]) for row in rows],
    )


def compare_pair(
    first: RunRecord, second: RunRecord, *, n_resamples: int, bootstrap_seed: int
) -> PairedDifference:
    """Bootstrap one pair of runs.

    Raises:
        ValueError: If the two runs did not score the same visits in the same order.
            Pairing rows that are not the same visit would give a meaningless interval.
    """
    subjects_a, labels_a, scores_a = _read_predictions(first.run_dir)
    subjects_b, labels_b, scores_b = _read_predictions(second.run_dir)
    if subjects_a != subjects_b or labels_a != labels_b:
        raise ValueError(
            f"{first.run_dir} and {second.run_dir} did not score the same test visits "
            "in the same order, so their predictions cannot be paired"
        )
    interval = bootstrap_auc_difference(
        labels_a,
        scores_a,
        scores_b,
        subjects_a,
        n_resamples=n_resamples,
        level=LEVEL,
        seed=bootstrap_seed,
    )
    return PairedDifference(
        first=first.arm,
        second=second.arm,
        seed=first.seed,
        dirty=first.dirty or second.dirty,
        difference=interval.point,
        lower=interval.lower,
        upper=interval.upper,
        n_resamples=interval.n_resamples,
    )


def compare_runs(
    records: Sequence[RunRecord],
    pairs: Sequence[tuple[str, str]],
    *,
    n_resamples: int,
    bootstrap_seed: int,
    seeds: Sequence[int] | None = None,
) -> list[PairedDifference]:
    """Every pair, on every seed both arms ran, or on exactly ``seeds`` if given.

    ``seeds`` restricts the pairing explicitly. It never skips a run quietly: every
    requested seed must exist for both arms, and its predictions must be readable, or
    the comparison fails. A lost predictions file therefore cannot shrink the table
    without anyone deciding it should (protocol amendment of 2026-12-13).

    Raises:
        ValueError: If an arm in ``pairs`` has no runs, two arms share no seed, or a
            requested seed is missing for either arm.
    """
    by_arm: dict[str, dict[int, RunRecord]] = {}
    for record in records:
        by_arm.setdefault(record.arm, {})[record.seed] = record
    differences: list[PairedDifference] = []
    for first, second in pairs:
        missing = [arm for arm in (first, second) if arm not in by_arm]
        if missing:
            raise ValueError(f"no recorded runs for arm {', '.join(missing)}")
        if seeds is None:
            paired = sorted(set(by_arm[first]) & set(by_arm[second]))
            if not paired:
                raise ValueError(f"{first} and {second} share no seed, so nothing can be paired")
        else:
            paired = sorted(set(seeds))
            for arm in (first, second):
                absent = [s for s in paired if s not in by_arm[arm]]
                if absent:
                    raise ValueError(
                        f"--seeds asks for seed {', '.join(map(str, absent))} but arm {arm} "
                        "has no recorded run for it"
                    )
        differences.extend(
            compare_pair(
                by_arm[first][s],
                by_arm[second][s],
                n_resamples=n_resamples,
                bootstrap_seed=bootstrap_seed,
            )
            for s in paired
        )
    return differences


def _markdown(
    differences: Sequence[PairedDifference],
    *,
    n_resamples: int,
    bootstrap_seed: int,
    seeds: Sequence[int] | None = None,
) -> str:
    lines = [
        "# Paired ROC-AUC differences on the test partition",
        "",
        "Generated by `python -m oasis_dl.cli.compare`; do not edit by hand.",
        f"Bootstrap over test subjects, both arms scored on each draw: {n_resamples} "
        f"resamples, bootstrap seed {bootstrap_seed}, {LEVEL:.0%} percentile interval. "
        f"*Detectable* is the smallest difference found with {POWER:.0%} power at a "
        f"two-sided {1 - LEVEL:.0%} level (normal "
        "approximation from the interval width). It counts test-sampling variance only, "
        "not the spread between training seeds, so it is a lower bound.",
        "",
    ]
    if seeds is not None:
        lines += [
            f"**Restricted to seed{'s' if len(seeds) > 1 else ''} "
            f"{', '.join(map(str, sorted(set(seeds))))}** (`--seeds`), not every seed the arms "
            "ran. See the protocol amendment of 2026-12-13 for why.",
            "",
        ]
    if any(d.dirty for d in differences):
        lines += [
            "**At least one run came from a dirty checkout; not reportable (ADR-0008).**",
            "",
        ]
    lines += [
        f"| Comparison | Seed | ROC-AUC difference | {LEVEL:.0%} interval | Detectable |",
        "|---|---|---|---|---|",
    ]
    for d in differences:
        lines.append(
            f"| {d.first} → {d.second} | {d.seed} | {d.difference:+.3f} | "
            f"[{d.lower:+.3f}, {d.upper:+.3f}] | {d.detectable:.3f} |"
        )
    lines += ["", "| Comparison | Seeds | Mean difference | Detectable (range over seeds) |"]
    lines.append("|---|---|---|---|")
    for first, second in dict.fromkeys((d.first, d.second) for d in differences):
        group = [d for d in differences if (d.first, d.second) == (first, second)]
        mean = sum(d.difference for d in group) / len(group)
        low = min(d.detectable for d in group)
        high = max(d.detectable for d in group)
        lines.append(
            f"| {first} → {second} | {len(group)} | {mean:+.3f} | {low:.3f} to {high:.3f} |"
        )
    return "\n".join(lines) + "\n"


def write_comparison(
    differences: Sequence[PairedDifference],
    out: Path,
    *,
    n_resamples: int,
    bootstrap_seed: int,
    seeds: Sequence[int] | None = None,
) -> list[Path]:
    """Write ``<out>.csv`` and ``<out>.md``."""
    out.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "first",
                "second",
                "seed",
                "dirty",
                "difference",
                "lower",
                "upper",
                "detectable",
                "n_resamples",
            ]
        )
        for d in differences:
            writer.writerow(
                [
                    d.first,
                    d.second,
                    d.seed,
                    d.dirty,
                    d.difference,
                    d.lower,
                    d.upper,
                    d.detectable,
                    d.n_resamples,
                ]
            )
    md_path = out.with_suffix(".md")
    md_path.write_text(
        _markdown(differences, n_resamples=n_resamples, bootstrap_seed=bootstrap_seed, seeds=seeds),
        encoding="utf-8",
    )
    return [csv_path, md_path]


def _pair(text: str) -> tuple[str, str]:
    first, sep, second = text.partition(":")
    if not sep or not first or not second:
        raise argparse.ArgumentTypeError(f"expected FIRST:SECOND, got {text!r}")
    return first, second


def main(argv: list[str] | None = None) -> int:
    """Pair the runs, bootstrap the differences, write the tables.

    Returns:
        0 on success, 1 when there are no runs or a pair cannot be formed.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--runs",
        type=Path,
        default=DEFAULT_RUNS,
        help=f"directory holding run records (default: {DEFAULT_RUNS})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"output path without extension (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--pairs",
        type=_pair,
        nargs="+",
        default=[_pair(p) for p in DEFAULT_PAIRS],
        help="FIRST:SECOND arm pairs; the difference is SECOND - FIRST "
        f"(default: {' '.join(DEFAULT_PAIRS)})",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="pair only these seeds; each must exist for both arms (default: every seed "
        "both arms ran)",
    )
    parser.add_argument("--n-resamples", type=int, default=DEFAULT_RESAMPLES)
    parser.add_argument("--bootstrap-seed", type=int, default=0, help="bootstrap seed (default: 0)")
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    records = collect_runs(arguments.runs)
    if not records:
        log.error("no completed runs under %s", arguments.runs)
        return 1
    try:
        differences = compare_runs(
            records,
            arguments.pairs,
            n_resamples=arguments.n_resamples,
            bootstrap_seed=arguments.bootstrap_seed,
            seeds=arguments.seeds,
        )
    except ValueError as error:
        log.error("%s", error)
        return 1

    paths = write_comparison(
        differences,
        arguments.out,
        n_resamples=arguments.n_resamples,
        bootstrap_seed=arguments.bootstrap_seed,
        seeds=arguments.seeds,
    )
    for path in paths:
        log.info("wrote %s", path)
    if any(d.dirty for d in differences):
        log.warning("at least one run came from a dirty checkout; not reportable (ADR-0008)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
