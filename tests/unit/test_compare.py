"""Paired comparison of arms on shared test visits — docs/protocol/evaluation.md.

Expected values are worked by hand. The worked example from test_metrics:

    y_true  = [0,   0,   1,    1  ]
    model a = [0.1, 0.4, 0.35, 0.8]   3 of 4 (neg, pos) pairs ordered -> ROC-AUC 0.75
    model b = [0.1, 0.2, 0.35, 0.8]   4 of 4 ordered                  -> ROC-AUC 1.00
    difference b - a = +0.25
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from oasis_dl.cli import compare
from oasis_dl.evaluation.bootstrap import bootstrap_auc_difference
from oasis_dl.evaluation.metrics import compute_metrics
from oasis_dl.evaluation.reporting import collect_runs

LABELS = [0, 0, 1, 1]
SUBJECTS = ["s1", "s2", "s3", "s4"]
MODEL_A = [0.1, 0.4, 0.35, 0.8]
MODEL_B = [0.1, 0.2, 0.35, 0.8]


class TestBootstrapAucDifference:
    def test_the_point_is_the_difference_on_the_real_sample(self) -> None:
        result = bootstrap_auc_difference(LABELS, MODEL_A, MODEL_B, SUBJECTS, seed=0)
        assert result.point == pytest.approx(0.25)

    def test_both_models_are_scored_on_the_same_draw(self) -> None:
        """A model and a rescaled copy rank every visit identically, so on every paired
        draw their AUCs are equal. Unpaired draws would scatter the difference."""
        rescaled = [2 * score + 1 for score in MODEL_A]
        result = bootstrap_auc_difference(
            LABELS, MODEL_A, rescaled, SUBJECTS, n_resamples=200, seed=0
        )
        assert (result.point, result.lower, result.upper) == (0.0, 0.0, 0.0)

    def test_a_perfect_model_against_a_reversed_one_differs_by_one_on_every_draw(
        self,
    ) -> None:
        reversed_scores = [0.9, 0.8, 0.2, 0.1]
        perfect = [0.1, 0.2, 0.8, 0.9]
        result = bootstrap_auc_difference(
            LABELS, reversed_scores, perfect, SUBJECTS, n_resamples=200, seed=0
        )
        assert (result.point, result.lower, result.upper) == (1.0, 1.0, 1.0)

    def test_single_class_draws_are_dropped_not_counted(self) -> None:
        result = bootstrap_auc_difference(
            LABELS, MODEL_A, MODEL_B, SUBJECTS, n_resamples=200, seed=0
        )
        # 4 subjects, 2 per class: a draw has one class with probability 2 * (1/2)^4.
        assert 0 < result.n_resamples < 200

    def test_the_same_seed_gives_the_same_interval(self) -> None:
        first = bootstrap_auc_difference(LABELS, MODEL_A, MODEL_B, SUBJECTS, seed=7)
        second = bootstrap_auc_difference(LABELS, MODEL_A, MODEL_B, SUBJECTS, seed=7)
        assert first == second

    def test_the_point_matches_the_reported_roc_auc_with_ties(self) -> None:
        """The difference must agree with the ROC-AUC each run reports. Scores are
        rounded so ties occur, the case a rank formula most easily gets wrong."""
        generator = np.random.default_rng(3)
        labels = generator.integers(0, 2, size=80)
        a = np.round(generator.random(80), 1)
        b = np.round(generator.random(80), 1)
        subjects = [f"s{i}" for i in range(80)]
        expected = (
            compute_metrics(labels, b, threshold=0.5).roc_auc
            - compute_metrics(labels, a, threshold=0.5).roc_auc
        )
        result = bootstrap_auc_difference(labels, a, b, subjects, n_resamples=10, seed=0)
        assert result.point == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("labels", "score_b", "message"),
        [
            ([0, 0, 1, 2], MODEL_B, "0 or 1"),
            (LABELS, [0.1, float("nan"), 0.35, 0.8], "finite"),
        ],
    )
    def test_inputs_that_would_be_silently_misread_are_refused(
        self, labels: list[int], score_b: list[float], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            bootstrap_auc_difference(labels, MODEL_A, score_b, SUBJECTS, seed=0)

    def test_mismatched_lengths_are_refused(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            bootstrap_auc_difference(LABELS, MODEL_A, MODEL_B[:3], SUBJECTS, seed=0)


def _write_run(
    root: Path,
    arm: str,
    seed: int,
    scores: list[float],
    *,
    subjects: list[str] = SUBJECTS,
    dirty: bool = False,
) -> None:
    run_dir = root / arm / f"seed{seed}"
    (run_dir / "artifacts").mkdir(parents=True)
    (run_dir / "provenance.json").write_text(
        json.dumps(
            {
                "run_id": f"{arm}-{seed}",
                "experiment": arm,
                "git_commit": "a" * 40,
                "git_dirty": dirty,
                "seed": seed,
                "timestamp": "2026-12-01T00:00:00+00:00",
                "manifest_path": "cohort.parquet",
                "python_version": "3.11.0",
                "platform": "test",
                "packages": {},
                "gpu": None,
                "config": {},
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
                "metrics": {"roc_auc": 0.5},
                "intervals": {},
            }
        )
    )
    with (run_dir / "artifacts" / "test_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject_id", "label", "score"])
        writer.writerows(zip(subjects, LABELS, scores, strict=True))


class TestCompareCommand:
    def test_it_writes_one_row_per_pair_and_seed(self, tmp_path: Path) -> None:
        runs = tmp_path / "runs"
        for seed in (1, 2):
            _write_run(runs, "B1", seed, MODEL_A)
            _write_run(runs, "PA", seed, MODEL_B)
        out = tmp_path / "paired"
        assert compare.main(["--runs", str(runs), "--out", str(out), "--pairs", "B1:PA"]) == 0

        with out.with_suffix(".csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert [(r["first"], r["second"], r["seed"]) for r in rows] == [
            ("B1", "PA", "1"),
            ("B1", "PA", "2"),
        ]
        assert float(rows[0]["difference"]) == pytest.approx(0.25)
        assert "| B1 → PA | 1 | +0.250 |" in out.with_suffix(".md").read_text(encoding="utf-8")

    def test_no_subject_identifier_reaches_the_tables(self, tmp_path: Path) -> None:
        runs = tmp_path / "runs"
        subjects = ["OAS3XXXX", "OAS3YYYY", "OAS3ZZZZ", "OAS3WWWW"]
        _write_run(runs, "B1", 1, MODEL_A, subjects=subjects)
        _write_run(runs, "PA", 1, MODEL_B, subjects=subjects)
        out = tmp_path / "paired"
        compare.main(["--runs", str(runs), "--out", str(out), "--pairs", "B1:PA"])
        written = out.with_suffix(".csv").read_text(encoding="utf-8") + out.with_suffix(
            ".md"
        ).read_text(encoding="utf-8")
        assert "OAS3" not in written

    def test_runs_that_scored_different_visits_are_refused(self, tmp_path: Path) -> None:
        runs = tmp_path / "runs"
        _write_run(runs, "B1", 1, MODEL_A)
        _write_run(runs, "PA", 1, MODEL_B, subjects=["s1", "s2", "s4", "s3"])
        out = tmp_path / "paired"
        assert compare.main(["--runs", str(runs), "--out", str(out), "--pairs", "B1:PA"]) == 1
        assert not out.with_suffix(".md").exists()

    def test_an_arm_with_no_runs_is_an_error(self, tmp_path: Path) -> None:
        runs = tmp_path / "runs"
        _write_run(runs, "B1", 1, MODEL_A)
        assert compare.main(["--runs", str(runs), "--pairs", "B1:PB"]) == 1

    def test_a_dirty_run_outside_the_compared_pairs_does_not_flag_the_table(
        self, tmp_path: Path
    ) -> None:
        runs = tmp_path / "runs"
        _write_run(runs, "B1", 1, MODEL_A)
        _write_run(runs, "PA", 1, MODEL_B)
        _write_run(runs, "PB", 1, MODEL_B, dirty=True)
        out = tmp_path / "paired"
        compare.main(["--runs", str(runs), "--out", str(out), "--pairs", "B1:PA"])
        assert "dirty checkout" not in out.with_suffix(".md").read_text(encoding="utf-8")

    def test_a_dirty_run_is_flagged_in_the_table(self, tmp_path: Path) -> None:
        runs = tmp_path / "runs"
        _write_run(runs, "B1", 1, MODEL_A, dirty=True)
        _write_run(runs, "PA", 1, MODEL_B)
        out = tmp_path / "paired"
        compare.main(["--runs", str(runs), "--out", str(out), "--pairs", "B1:PA"])
        assert "dirty checkout" in out.with_suffix(".md").read_text(encoding="utf-8")

    def test_missing_predictions_are_an_error_not_a_crash(self, tmp_path: Path) -> None:
        """The predictions stay on the training machine; anywhere else, say so."""
        runs = tmp_path / "runs"
        _write_run(runs, "B1", 1, MODEL_A)
        _write_run(runs, "PA", 1, MODEL_B)
        (runs / "PA" / "seed1" / "artifacts" / "test_predictions.csv").unlink()
        assert compare.main(["--runs", str(runs), "--pairs", "B1:PA"]) == 1


class TestSeedsRestriction:
    """``--seeds`` pairs exactly the seeds asked for (protocol amendment of 2026-12-13):
    B1 seed 3's predictions were lost, so B1 → B2 is paired on seeds 1 and 2 only."""

    @staticmethod
    def _b1_without_seed3_predictions(runs: Path) -> None:
        for seed in (1, 2, 3):
            _write_run(runs, "B1", seed, MODEL_A)
            _write_run(runs, "B2", seed, MODEL_B)
        (runs / "B1" / "seed3" / "artifacts" / "test_predictions.csv").unlink()

    def test_it_pairs_only_the_requested_seeds(self, tmp_path: Path) -> None:
        runs = tmp_path / "runs"
        self._b1_without_seed3_predictions(runs)
        out = tmp_path / "paired"
        argv = ["--runs", str(runs), "--out", str(out), "--pairs", "B1:B2", "--seeds", "1", "2"]
        assert compare.main(argv) == 0

        with out.with_suffix(".csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert [(r["first"], r["second"], r["seed"]) for r in rows] == [
            ("B1", "B2", "1"),
            ("B1", "B2", "2"),
        ]
        assert "Restricted to seeds 1, 2" in out.with_suffix(".md").read_text(encoding="utf-8")

    def test_without_seeds_a_missing_predictions_file_still_fails(self, tmp_path: Path) -> None:
        runs = tmp_path / "runs"
        self._b1_without_seed3_predictions(runs)
        out = tmp_path / "paired"
        assert compare.main(["--runs", str(runs), "--out", str(out), "--pairs", "B1:B2"]) == 1
        assert not out.with_suffix(".md").exists()

    def test_a_requested_seed_with_lost_predictions_still_fails(self, tmp_path: Path) -> None:
        runs = tmp_path / "runs"
        self._b1_without_seed3_predictions(runs)
        argv = ["--runs", str(runs), "--pairs", "B1:B2", "--seeds", "1", "2", "3"]
        assert compare.main(argv) == 1

    def test_a_requested_seed_an_arm_never_ran_is_an_error(self, tmp_path: Path) -> None:
        runs = tmp_path / "runs"
        self._b1_without_seed3_predictions(runs)
        out = tmp_path / "paired"
        argv = ["--runs", str(runs), "--out", str(out), "--pairs", "B1:B2", "--seeds", "1", "4"]
        assert compare.main(argv) == 1
        assert not out.with_suffix(".md").exists()

    def test_the_error_names_the_arm_and_the_seed(self, tmp_path: Path) -> None:
        runs = tmp_path / "runs"
        self._b1_without_seed3_predictions(runs)
        with pytest.raises(ValueError, match="seed 4 but arm B1"):
            compare.compare_runs(
                collect_runs(runs),
                [("B1", "B2")],
                n_resamples=10,
                bootstrap_seed=0,
                seeds=[4],
            )

    def test_an_unrestricted_table_says_nothing_about_seeds(self, tmp_path: Path) -> None:
        runs = tmp_path / "runs"
        _write_run(runs, "B1", 1, MODEL_A)
        _write_run(runs, "B2", 1, MODEL_B)
        out = tmp_path / "paired"
        compare.main(["--runs", str(runs), "--out", str(out), "--pairs", "B1:B2"])
        assert "Restricted" not in out.with_suffix(".md").read_text(encoding="utf-8")
