"""Tune each arm on validation, train its chosen setting with several seeds, then
evaluate those runs on test.

``make tune``            tune every arm in ``configs/sweep.yaml`` on validation
``make final``           train each arm's chosen setting once per final seed
``make evaluate-final``  read the test partition, once per final run
``python -m oasis_dl.cli.sweep status``   what is done, what is left

Each run is an ordinary ``oasis_dl.cli.train`` / ``oasis_dl.cli.evaluate`` subprocess,
so a sweep run is recorded exactly like a hand-started one (provenance, history,
checkpoints). Every command can be re-run after a crash: finished runs are skipped and
an unfinished run resumes from its ``artifacts/last.pt``.

Layout under ``--runs`` (default ``experiments``)::

    tuning/<arm>/<setting>/      one run per candidate setting, tuning seed
    tuning/selection.json        each arm's chosen setting and every candidate's score
    final/<arm>/seed<k>/         the chosen setting, one run per final seed

The controls this keeps:

- **Tuning reads validation only.** A candidate's score is the best validation ROC-AUC
  in its ``history.csv``; nothing here reads test while choosing.
- **Test is read once per arm, after tuning.** ``evaluate`` refuses until the operator
  passes ``--tuning-complete`` and every final run of every arm has finished, and it
  only ever evaluates ``final/`` runs, never tuning candidates. ``oasis_dl.cli.evaluate``
  itself refuses a second evaluation of a run.
- **Nothing changes between tuning and the final runs.** ``final`` and ``evaluate``
  refuse if ``configs/sweep.yaml`` or the extra ``--override`` values differ from what
  tuning used.
- **No dirty checkouts.** Every command refuses uncommitted changes unless
  ``--allow-dirty`` is passed; a run from a dirty checkout cannot be reported (ADR-0008).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import logging
import math
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from oasis_dl.cli import CONFIG_PATH
from oasis_dl.evaluation.reporting import RESULTS_FILENAME
from oasis_dl.training.loop import (
    ARTIFACTS_DIRNAME,
    BEST_CHECKPOINT_FILENAME,
    HISTORY_FILENAME,
    LAST_CHECKPOINT_FILENAME,
)
from oasis_dl.utils.provenance import git_is_dirty

log = logging.getLogger(__name__)

REPO_ROOT = Path(CONFIG_PATH).parent
DEFAULT_SPEC = Path(CONFIG_PATH) / "sweep.yaml"
DEFAULT_RUNS = Path("experiments")

RUN_RECORD_FILENAME = "sweep_run.json"
SELECTION_FILENAME = "selection.json"
TUNING_DIRNAME = "tuning"
FINAL_DIRNAME = "final"
VALIDATION_METRIC = "val_roc_auc"

# Set by this module for every run, so an --override may not set them too.
RESERVED_KEYS = frozenset(
    {
        "experiment",
        "training.seed",
        "training.resume",
        "hydra.run.dir",
        "evaluation.checkpoint_path",
    }
)


class SweepError(RuntimeError):
    """A sweep command refused to continue. The message says why and what to do."""


@dataclass(frozen=True)
class ArmSpec:
    """One arm of the sweep.

    Attributes:
        name: The arm's short name (``B1``, ``PA``, ``PB``).
        experiment: The ``experiment=`` config that defines the arm.
        grid: Candidate values per config key; every combination is one tuning run.
        inherit: Another arm whose chosen setting this arm starts from.
    """

    name: str
    experiment: str
    grid: dict[str, list[Any]]
    inherit: str | None = None


@dataclass(frozen=True)
class SweepSpec:
    tuning_seed: int
    final_seeds: tuple[int, ...]
    arms: tuple[ArmSpec, ...]

    def arm(self, name: str) -> ArmSpec:
        return next(arm for arm in self.arms if arm.name == name)


@dataclass(frozen=True)
class Candidate:
    """One tuning run and its validation score (NaN if it never produced one)."""

    label: str
    overrides: dict[str, Any]
    score: float


def load_spec(path: Path) -> SweepSpec:
    """Read and check ``configs/sweep.yaml``.

    Raises:
        SweepError: On a malformed spec: no arms, a repeated arm name, an empty grid,
            an ``inherit`` that does not name an *earlier* arm, or no final seeds.
    """
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(raw, dict):
        raise SweepError(f"{path}: expected a mapping at the top level")

    arms: list[ArmSpec] = []
    for entry in raw.get("arms") or []:
        name = str(entry["name"])
        if any(arm.name == name for arm in arms):
            raise SweepError(f"{path}: arm {name} is listed twice")
        grid = {str(key): list(values) for key, values in (entry.get("grid") or {}).items()}
        if not grid or any(not values for values in grid.values()):
            raise SweepError(f"{path}: arm {name} needs a grid with at least one value per key")
        reserved = RESERVED_KEYS.intersection(grid)
        if reserved:
            raise SweepError(f"{path}: arm {name} may not tune {sorted(reserved)}")
        inherit = entry.get("inherit")
        if inherit is not None and not any(arm.name == inherit for arm in arms):
            raise SweepError(
                f"{path}: arm {name} inherits from {inherit}, which must be listed before it"
            )
        arms.append(
            ArmSpec(
                name=name,
                experiment=str(entry["experiment"]),
                grid=grid,
                inherit=None if inherit is None else str(inherit),
            )
        )
    if not arms:
        raise SweepError(f"{path}: no arms listed")

    final_seeds = tuple(int(seed) for seed in raw.get("final_seeds") or [])
    if not final_seeds or len(set(final_seeds)) != len(final_seeds):
        raise SweepError(f"{path}: final_seeds must be a non-empty list of distinct seeds")
    return SweepSpec(tuning_seed=int(raw["tuning_seed"]), final_seeds=final_seeds, arms=tuple(arms))


def format_value(value: Any) -> str:
    """A value as Hydra reads it on the command line."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def grid_points(grid: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """Every combination of the grid, in the order the spec lists keys and values."""
    keys = list(grid)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*grid.values())]


def point_label(point: Mapping[str, Any]) -> str:
    """A directory name for one setting, e.g. ``learning_rate-0.0001``.

    Uses neither ``=`` nor ``,``: both mean something in a Hydra override, and the label
    ends up inside ``hydra.run.dir=...``.
    """
    return "_".join(
        f"{key.rsplit('.', 1)[-1]}-{format_value(value)}" for key, value in point.items()
    )


def best_validation_auc(run_dir: Path) -> float:
    """The best validation ROC-AUC the run reached: the epoch its ``best.pt`` holds.

    NaN when the run recorded no finite value. Reads ``history.csv`` only; no model is
    loaded and no partition is read.
    """
    path = run_dir / HISTORY_FILENAME
    if not path.is_file():
        return math.nan
    with path.open(newline="") as handle:
        values = [float(row[VALIDATION_METRIC]) for row in csv.DictReader(handle)]
    finite = [value for value in values if math.isfinite(value)]
    return max(finite) if finite else math.nan


def choose(arm: str, candidates: Sequence[Candidate]) -> Candidate:
    """The candidate with the highest validation score; on a tie, the first listed.

    Raises:
        SweepError: If no candidate has a finite score, since there is then nothing to
            choose on and any pick would be arbitrary.
    """
    best: Candidate | None = None
    for candidate in candidates:
        if math.isfinite(candidate.score) and (best is None or candidate.score > best.score):
            best = candidate
    if best is None:
        raise SweepError(
            f"{arm}: no tuning run produced a finite validation ROC-AUC, so there is "
            f"nothing to choose on. Check each run's history.csv."
        )
    return best


def parse_overrides(values: Sequence[str], spec: SweepSpec) -> list[str]:
    """Check the extra ``--override key=value`` arguments applied to every run.

    Raises:
        SweepError: If one is malformed, or sets a key the sweep itself sets or tunes.
    """
    tuned = {key for arm in spec.arms for key in arm.grid}
    for value in values:
        key, sep, _ = value.partition("=")
        if not sep or not key:
            raise SweepError(f"--override {value!r} is not key=value")
        if key.lstrip("+~") in RESERVED_KEYS | tuned:
            raise SweepError(f"--override may not set {key}: the sweep sets it")
    return list(values)


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    assert isinstance(data, dict)
    return data


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write through a temporary file, so a crash never leaves half a record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _run_record(
    *,
    arm: str,
    experiment: str,
    stage: str,
    seed: int,
    overrides: Mapping[str, Any],
    base_overrides: Sequence[str],
) -> dict[str, Any]:
    return {
        "arm": arm,
        "experiment": experiment,
        "stage": stage,
        "seed": seed,
        "overrides": dict(overrides),
        "base_overrides": list(base_overrides),
    }


def _is_complete(run_dir: Path) -> bool:
    path = run_dir / RUN_RECORD_FILENAME
    return path.is_file() and bool(_read_json(path).get("completed"))


def _train_command(record: Mapping[str, Any], run_dir: Path, *, resume: bool) -> list[str]:
    return [
        sys.executable,
        "-m",
        "oasis_dl.cli.train",
        f"experiment={record['experiment']}",
        *(f"{key}={format_value(value)}" for key, value in record["overrides"].items()),
        f"training.seed={record['seed']}",
        *record["base_overrides"],
        f"training.resume={'true' if resume else 'false'}",
        f"hydra.run.dir={run_dir}",
    ]


def run_training(run_dir: Path, record: dict[str, Any]) -> None:
    """Train one run to completion, or resume it, or skip it if it already finished.

    Raises:
        SweepError: If the directory holds a run with a different setting (the spec was
            edited mid-sweep), or the training subprocess fails.
    """
    record_path = run_dir / RUN_RECORD_FILENAME
    if record_path.is_file():
        existing = _read_json(record_path)
        if {key: existing.get(key) for key in record} != record:
            raise SweepError(
                f"{run_dir} holds a run with a different setting than the sweep now "
                f"asks for. Restore configs/sweep.yaml, or move that directory away."
            )
        if existing.get("completed"):
            log.info("already complete, skipping: %s", run_dir)
            return

    resume = (run_dir / ARTIFACTS_DIRNAME / LAST_CHECKPOINT_FILENAME).is_file()
    _write_json(record_path, {**record, "completed": False})
    log.info("%s %s: %s", "resuming" if resume else "training", record["arm"], run_dir)
    result = subprocess.run(_train_command(record, run_dir, resume=resume), check=False)
    if result.returncode != 0:
        raise SweepError(
            f"training failed (exit {result.returncode}) for {run_dir}. Fix the cause and "
            f"run the same command again: it resumes from the last finished epoch."
        )
    _write_json(record_path, {**record, "completed": True})


def tune(spec: SweepSpec, runs: Path, base_overrides: Sequence[str]) -> dict[str, Any]:
    """Train every candidate of every arm on the tuning seed and choose on validation.

    Arms run in spec order, so an arm that inherits finds its parent already chosen.
    The choice for each arm is written to ``tuning/selection.json`` as soon as it is
    made.
    """
    selection_path = runs / TUNING_DIRNAME / SELECTION_FILENAME
    chosen: dict[str, Any] = {}
    for arm in spec.arms:
        inherited = dict(chosen[arm.inherit]["overrides"]) if arm.inherit else {}
        candidates = []
        for point in grid_points(arm.grid):
            label = point_label(point)
            overrides = {**inherited, **point}
            run_dir = runs / TUNING_DIRNAME / arm.name / label
            run_training(
                run_dir,
                _run_record(
                    arm=arm.name,
                    experiment=arm.experiment,
                    stage="tuning",
                    seed=spec.tuning_seed,
                    overrides=overrides,
                    base_overrides=base_overrides,
                ),
            )
            candidates.append(Candidate(label, overrides, best_validation_auc(run_dir)))

        best = choose(arm.name, candidates)
        chosen[arm.name] = {
            "experiment": arm.experiment,
            "label": best.label,
            "overrides": best.overrides,
            "validation_roc_auc": best.score,
            "candidates": [
                {
                    "label": c.label,
                    "overrides": c.overrides,
                    "validation_roc_auc": c.score if math.isfinite(c.score) else None,
                }
                for c in candidates
            ],
        }
        log.info("%s: chose %s (validation ROC-AUC %.4f)", arm.name, best.label, best.score)
        _write_json(
            selection_path,
            {
                "tuning_seed": spec.tuning_seed,
                "base_overrides": list(base_overrides),
                "arms": chosen,
            },
        )
    return chosen


def load_selection(spec: SweepSpec, runs: Path, base_overrides: Sequence[str]) -> dict[str, Any]:
    """The tuning result, checked against the spec and overrides used now.

    Raises:
        SweepError: If tuning has not finished, or the spec or overrides changed since,
            so the final runs would not be the setting validation chose.
    """
    path = runs / TUNING_DIRNAME / SELECTION_FILENAME
    if not path.is_file():
        raise SweepError(f"no {path}: run `make tune` first")
    selection = _read_json(path)
    if list(selection.get("base_overrides", [])) != list(base_overrides):
        raise SweepError(
            f"tuning ran with --override {selection.get('base_overrides')} but this "
            f"command has {list(base_overrides)}. Use the same ones."
        )
    if int(selection.get("tuning_seed", -1)) != spec.tuning_seed:
        raise SweepError("tuning_seed in configs/sweep.yaml changed since tuning. Re-run tune.")
    arms = selection.get("arms", {})
    for arm in spec.arms:
        if arm.name not in arms:
            raise SweepError(f"{arm.name} has not been tuned yet: run `make tune`")
        labels = [c["label"] for c in arms[arm.name]["candidates"]]
        if labels != [point_label(point) for point in grid_points(arm.grid)]:
            raise SweepError(
                f"{arm.name}'s grid in configs/sweep.yaml changed since tuning. Re-run tune."
            )
        if arms[arm.name]["experiment"] != arm.experiment:
            raise SweepError(f"{arm.name}'s experiment changed since tuning. Re-run tune.")
    return arms


def final_run_dir(runs: Path, arm: str, seed: int) -> Path:
    return runs / FINAL_DIRNAME / arm / f"seed{seed}"


def final(spec: SweepSpec, runs: Path, base_overrides: Sequence[str]) -> None:
    """Train each arm's chosen setting once per final seed."""
    chosen = load_selection(spec, runs, base_overrides)
    for arm in spec.arms:
        for seed in spec.final_seeds:
            run_training(
                final_run_dir(runs, arm.name, seed),
                _run_record(
                    arm=arm.name,
                    experiment=arm.experiment,
                    stage="final",
                    seed=seed,
                    overrides=chosen[arm.name]["overrides"],
                    base_overrides=base_overrides,
                ),
            )


def evaluate(
    spec: SweepSpec, runs: Path, base_overrides: Sequence[str], *, tuning_complete: bool
) -> None:
    """Evaluate every final run on test, once.

    Raises:
        SweepError: Without ``tuning_complete``, or if any final run of any arm has not
            finished. Both are checked before the first test read.
    """
    if not tuning_complete:
        raise SweepError(
            "evaluate reads the test partition, and each run can be evaluated only once. "
            "Pass --tuning-complete when tuning and every final run are finished."
        )
    chosen = load_selection(spec, runs, base_overrides)
    pending = [
        final_run_dir(runs, arm.name, seed)
        for arm in spec.arms
        for seed in spec.final_seeds
        if not _is_complete(final_run_dir(runs, arm.name, seed))
    ]
    if pending:
        raise SweepError(
            f"{len(pending)} final run(s) have not finished, e.g. {pending[0]}. Run "
            f"`make final` first; no test data has been read."
        )

    for arm in spec.arms:
        for seed in spec.final_seeds:
            run_dir = final_run_dir(runs, arm.name, seed)
            if (run_dir / RESULTS_FILENAME).exists():
                log.info("already evaluated, skipping: %s", run_dir)
                continue
            command = [
                sys.executable,
                "-m",
                "oasis_dl.cli.evaluate",
                f"experiment={arm.experiment}",
                *(
                    f"{key}={format_value(value)}"
                    for key, value in chosen[arm.name]["overrides"].items()
                ),
                f"training.seed={seed}",
                *base_overrides,
                f"evaluation.checkpoint_path={run_dir / BEST_CHECKPOINT_FILENAME}",
                f"hydra.run.dir={run_dir / 'evaluation'}",
            ]
            log.info("evaluating %s on test: %s", arm.name, run_dir)
            result = subprocess.run(command, check=False)
            if result.returncode != 0:
                raise SweepError(f"evaluation failed (exit {result.returncode}) for {run_dir}")


def status(spec: SweepSpec, runs: Path) -> list[str]:
    """One line per run: tuning candidates with their scores, then final runs."""

    def state(run_dir: Path) -> str:
        if _is_complete(run_dir):
            return "done"
        return "unfinished" if run_dir.exists() else "not started"

    lines = []
    selection_path = runs / TUNING_DIRNAME / SELECTION_FILENAME
    chosen = _read_json(selection_path).get("arms", {}) if selection_path.is_file() else {}
    for arm in spec.arms:
        lines.append(f"{arm.name} ({arm.experiment})")
        for point in grid_points(arm.grid):
            label = point_label(point)
            run_dir = runs / TUNING_DIRNAME / arm.name / label
            score = best_validation_auc(run_dir)
            mark = " <- chosen" if chosen.get(arm.name, {}).get("label") == label else ""
            shown = f"{score:.4f}" if math.isfinite(score) else "-"
            lines.append(f"  tuning {label}: {state(run_dir)}, val ROC-AUC {shown}{mark}")
        for seed in spec.final_seeds:
            run_dir = final_run_dir(runs, arm.name, seed)
            tested = "evaluated" if (run_dir / RESULTS_FILENAME).exists() else "not evaluated"
            lines.append(f"  final seed{seed}: {state(run_dir)}, {tested}")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["tune", "final", "evaluate", "status"])
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC, help="the sweep spec")
    parser.add_argument(
        "--runs", type=Path, default=DEFAULT_RUNS, help="where runs go (default: experiments)"
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="a Hydra override applied to every run; must be the same for every command",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="run despite uncommitted changes; such runs cannot be reported (ADR-0008)",
    )
    parser.add_argument(
        "--tuning-complete",
        action="store_true",
        help="evaluate only: confirm tuning is over, so reading test is allowed",
    )
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        spec = load_spec(arguments.spec)
        runs = arguments.runs.resolve()
        if arguments.command == "status":
            print("\n".join(status(spec, runs)))
            return 0
        if not arguments.allow_dirty and git_is_dirty(REPO_ROOT):
            raise SweepError(
                "the checkout has uncommitted changes, so these runs could not be "
                "reported (ADR-0008). Commit or stash them, or pass --allow-dirty to "
                "experiment."
            )
        base_overrides = parse_overrides(arguments.override, spec)
        if arguments.command == "tune":
            tune(spec, runs, base_overrides)
        elif arguments.command == "final":
            final(spec, runs, base_overrides)
        else:
            evaluate(spec, runs, base_overrides, tuning_complete=arguments.tuning_complete)
    except SweepError as error:
        log.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
