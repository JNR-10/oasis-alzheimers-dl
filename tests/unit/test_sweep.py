"""The sweep's choices and refusals, without training anything.

The end-to-end run (real training and evaluation subprocesses on synthetic data) is in
tests/integration/test_sweep_cli.py.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from oasis_dl.cli import sweep
from oasis_dl.cli.sweep import (
    Candidate,
    SweepError,
    best_validation_auc,
    choose,
    grid_points,
    load_spec,
    parse_overrides,
    point_label,
)

SPEC = """
tuning_seed: 42
final_seeds: [1, 2]
arms:
  - name: PA
    experiment: proposed_a_longitudinal
    grid:
      training.learning_rate: [3.0e-5, 1.0e-4]
  - name: PB
    experiment: proposed_b_anatomy
    inherit: PA
    grid:
      training.anatomy_weight: [0.1, 0.3]
"""


def _spec(tmp_path: Path, text: str = SPEC) -> Path:
    path = tmp_path / "sweep.yaml"
    path.write_text(text)
    return path


def _history(run_dir: Path, values: list[str]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = ["epoch,val_roc_auc"] + [f"{i},{v}" for i, v in enumerate(values)]
    (run_dir / "history.csv").write_text("\n".join(rows) + "\n")


class TestSpec:
    def test_the_repository_spec_loads(self) -> None:
        spec = load_spec(sweep.DEFAULT_SPEC)
        assert [arm.name for arm in spec.arms] == ["B1", "PA", "PB", "B2"]
        assert spec.arm("PB").inherit == "PA"
        # Equal tuning budget: every arm tries the same number of settings.
        assert {len(grid_points(arm.grid)) for arm in spec.arms} == {3}

    def test_an_arm_may_only_inherit_from_an_earlier_one(self, tmp_path: Path) -> None:
        text = SPEC.replace("inherit: PA", "inherit: PC")
        with pytest.raises(SweepError, match="must be listed before it"):
            load_spec(_spec(tmp_path, text))

    def test_an_empty_grid_is_refused(self, tmp_path: Path) -> None:
        text = SPEC.replace("[0.1, 0.3]", "[]")
        with pytest.raises(SweepError, match="at least one value"):
            load_spec(_spec(tmp_path, text))

    def test_the_seed_cannot_be_tuned(self, tmp_path: Path) -> None:
        text = SPEC.replace("training.anatomy_weight", "training.seed")
        with pytest.raises(SweepError, match="may not tune"):
            load_spec(_spec(tmp_path, text))

    def test_repeated_final_seeds_are_refused(self, tmp_path: Path) -> None:
        with pytest.raises(SweepError, match="distinct"):
            load_spec(_spec(tmp_path, SPEC.replace("[1, 2]", "[1, 1]")))


class TestGrid:
    def test_every_combination_in_spec_order(self) -> None:
        points = grid_points({"a.x": [1, 2], "b.y": [0.5, 1.5]})
        assert points == [
            {"a.x": 1, "b.y": 0.5},
            {"a.x": 1, "b.y": 1.5},
            {"a.x": 2, "b.y": 0.5},
            {"a.x": 2, "b.y": 1.5},
        ]

    def test_labels_are_safe_inside_a_hydra_override(self) -> None:
        label = point_label({"training.learning_rate": 3e-05, "training.anatomy_weight": 0.1})
        assert label == "learning_rate-3e-05_anatomy_weight-0.1"
        assert "=" not in label and "," not in label


class TestChoosing:
    def test_the_best_validation_score_in_the_history_is_the_runs_score(
        self, tmp_path: Path
    ) -> None:
        _history(tmp_path, ["0.61", "nan", "0.74", "0.70"])
        assert best_validation_auc(tmp_path) == pytest.approx(0.74)

    def test_a_run_without_a_history_has_no_score(self, tmp_path: Path) -> None:
        assert math.isnan(best_validation_auc(tmp_path / "missing"))

    def test_the_highest_score_wins_and_a_tie_keeps_the_first(self) -> None:
        a = Candidate("a", {}, 0.70)
        b = Candidate("b", {}, 0.80)
        c = Candidate("c", {}, 0.80)
        assert choose("PA", [a, b, c]) is b

    def test_a_run_with_no_score_is_never_chosen(self) -> None:
        a = Candidate("a", {}, math.nan)
        b = Candidate("b", {}, 0.55)
        assert choose("PA", [a, b]) is b

    def test_nothing_to_choose_on_is_refused(self) -> None:
        with pytest.raises(SweepError, match="nothing to choose on"):
            choose("PA", [Candidate("a", {}, math.nan)])


class TestOverrides:
    def test_an_override_may_not_set_what_the_sweep_sets(self, tmp_path: Path) -> None:
        spec = load_spec(_spec(tmp_path))
        for key in ("training.seed", "hydra.run.dir", "training.learning_rate"):
            with pytest.raises(SweepError, match="the sweep sets it"):
                parse_overrides([f"{key}=1"], spec)

    def test_a_malformed_override_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(SweepError, match="key=value"):
            parse_overrides(["training.num_workers"], load_spec(_spec(tmp_path)))


def _fake_tuning(runs: Path, spec_path: Path, *, base_overrides: list[str]) -> None:
    """A selection.json as tune would write it, without training anything."""
    spec = load_spec(spec_path)
    arms = {}
    for arm in spec.arms:
        points = grid_points(arm.grid)
        arms[arm.name] = {
            "experiment": arm.experiment,
            "label": point_label(points[0]),
            "overrides": points[0],
            "validation_roc_auc": 0.7,
            "candidates": [
                {"label": point_label(p), "overrides": p, "validation_roc_auc": 0.7} for p in points
            ],
        }
    path = runs / "tuning" / "selection.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"tuning_seed": 42, "base_overrides": base_overrides, "arms": arms}))


class TestRefusals:
    """Each of these must stop before any training or evaluation subprocess starts."""

    @pytest.fixture(autouse=True)
    def _no_subprocess(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def refuse(*args: object, **kwargs: object) -> None:
            raise AssertionError("a subprocess was started")

        monkeypatch.setattr(sweep.subprocess, "run", refuse)
        monkeypatch.setattr(sweep, "git_is_dirty", lambda repo=None: False)

    def _main(self, spec: Path, runs: Path, *args: str) -> int:
        return sweep.main([*args, "--spec", str(spec), "--runs", str(runs), "--allow-dirty"])

    def test_evaluate_needs_the_operator_to_confirm_tuning_is_over(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = _spec(tmp_path)
        _fake_tuning(tmp_path / "runs", spec, base_overrides=[])
        assert self._main(spec, tmp_path / "runs", "evaluate") == 1
        assert "--tuning-complete" in caplog.text

    def test_evaluate_waits_for_every_final_run(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = _spec(tmp_path)
        runs = tmp_path / "runs"
        _fake_tuning(runs, spec, base_overrides=[])
        done = runs / "final" / "PA" / "seed1"
        done.mkdir(parents=True)
        (done / "sweep_run.json").write_text(json.dumps({"completed": True}))
        assert self._main(spec, runs, "evaluate", "--tuning-complete") == 1
        assert "3 final run(s) have not finished" in caplog.text
        assert "no test data has been read" in caplog.text

    def test_final_runs_need_tuning_first(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        assert self._main(_spec(tmp_path), tmp_path / "runs", "final") == 1
        assert "make tune" in caplog.text

    def test_final_runs_refuse_a_grid_changed_since_tuning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = _spec(tmp_path)
        _fake_tuning(tmp_path / "runs", spec, base_overrides=[])
        spec.write_text(SPEC.replace("[0.1, 0.3]", "[0.1, 1.0]"))
        assert self._main(spec, tmp_path / "runs", "final") == 1
        assert "PB's grid in configs/sweep.yaml changed since tuning" in caplog.text

    def test_final_runs_refuse_different_overrides_from_tuning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = _spec(tmp_path)
        _fake_tuning(tmp_path / "runs", spec, base_overrides=["training.num_workers=8"])
        assert self._main(spec, tmp_path / "runs", "final") == 1
        assert "Use the same ones" in caplog.text

    def test_a_dirty_checkout_is_refused_without_allow_dirty(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(sweep, "git_is_dirty", lambda repo=None: True)
        code = sweep.main(["tune", "--spec", str(_spec(tmp_path)), "--runs", str(tmp_path)])
        assert code == 1
        assert "uncommitted changes" in caplog.text

    def test_a_run_directory_holding_another_setting_is_refused(self, tmp_path: Path) -> None:
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        record = {
            "arm": "PA",
            "experiment": "x",
            "stage": "tuning",
            "seed": 42,
            "overrides": {"training.learning_rate": 0.001},
            "base_overrides": [],
        }
        (run_dir / "sweep_run.json").write_text(json.dumps({**record, "completed": True}))
        changed = {**record, "overrides": {"training.learning_rate": 0.0001}}
        with pytest.raises(SweepError, match="different setting"):
            sweep.run_training(run_dir, changed)
