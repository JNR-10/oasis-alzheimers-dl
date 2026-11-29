"""The shared training loop — #8.

One loop for every arm, so no arm can receive a budget, a schedule or a stopping rule
another did not. The properties here are about *what the loop decides*, tested with a
scripted model rather than a real one: a real 3D network makes these assertions slow and
stochastic, and what is under test is the loop's bookkeeping, not whether a ResNet
learns.

Two properties fail silently:

- Early stopping on validation **loss** rather than ROC-AUC. The run still completes and
  still reports a number; it is simply the wrong checkpoint, chosen against a quantity
  the protocol does not compare on.
- Gradient accumulation that steps per micro-batch. Training proceeds, loss falls, and
  the effective batch size is quietly N times smaller than recorded.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import ClassVar

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from oasis_dl.data.dataset import SequenceBatch
from oasis_dl.training.loop import TrainingConfig, evaluate_split, pos_weight_from_labels, train
from oasis_dl.training.losses import CombinedObjective
from oasis_dl.types import Label, SessionId, SubjectId, Visit, VisitSequence
from oasis_dl.utils.provenance import RunProvenance


class _Batches(Dataset[SequenceBatch]):
    """A dataset whose items are already collated batches.

    ``sequences`` stands in for the records a real ``VisitSequenceDataset`` exposes, so
    the loop's scaler fit can be pointed at statistics that differ from the batches.
    """

    def __init__(
        self, batches: list[SequenceBatch], sequences: list[VisitSequence] | None = None
    ) -> None:
        self.batches = batches
        if sequences is not None:
            self.sequences = sequences

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, index: int) -> SequenceBatch:
        return self.batches[index]


def _loader(
    batches: list[SequenceBatch], sequences: list[VisitSequence] | None = None
) -> DataLoader[SequenceBatch]:
    return DataLoader(_Batches(batches, sequences), batch_size=None, shuffle=False)


def _batch(labels: list[int], subject_prefix: str = "S") -> SequenceBatch:
    n = len(labels)
    return SequenceBatch(
        scans=torch.zeros(n, 1, 1, 2, 2, 2),
        elapsed_days=torch.zeros(n, 1),
        mask=torch.ones(n, 1, dtype=torch.bool),
        labels=torch.tensor(labels),
        anatomy_targets=None,
        anatomy_mask=None,
        subject_ids=tuple(f"{subject_prefix}{i}" for i in range(n)),
    )


class _ScriptedModel(nn.Module):
    """Emits a scripted score vector on each successive eval pass.

    Lets a test state the validation curve directly — "AUC goes 0.6, 0.9, 0.7" — and
    assert what the loop does with it, without waiting for a real model to produce that
    curve by chance.
    """

    def __init__(self, eval_scores: list[list[float]], train_logit: float = 0.0) -> None:
        super().__init__()
        self.eval_scores = eval_scores
        self.calls = 0
        self.weight = nn.Parameter(torch.tensor(train_logit))

    def forward(self, batch: SequenceBatch) -> dict[str, torch.Tensor]:
        n = batch.labels.shape[0]
        if self.training:
            return {"logits": self.weight.expand(n)}
        scores = self.eval_scores[min(self.calls, len(self.eval_scores) - 1)]
        self.calls += 1
        return {"logits": torch.tensor(scores).logit().clamp(-20, 20)}


def _history(output_dir: Path) -> list[dict[str, str]]:
    with (output_dir / "history.csv").open() as handle:
        return list(csv.DictReader(handle))


PERFECT = [0.1, 0.2, 0.8, 0.9]
MIDDLING = [0.4, 0.6, 0.45, 0.55]
CHANCE = [0.5, 0.5, 0.5, 0.5]
LABELS = [0, 0, 1, 1]


def _run(
    eval_scores: list[list[float]], tmp_path: Path, **overrides: object
) -> tuple[Path, _ScriptedModel, list[dict[str, str]]]:
    model = _ScriptedModel(eval_scores)
    settings: dict[str, object] = {
        "max_epochs": len(eval_scores),
        "mixed_precision": False,
        "batch_size": 1,
        "accumulate_grad_batches": 1,
        "early_stopping_patience": 2,
    }
    settings.update(overrides)
    config = TrainingConfig(**settings)  # type: ignore[arg-type]
    best = train(
        model=model,
        train_loader=_loader([_batch(LABELS)]),
        val_loader=_loader([_batch(LABELS)]),
        objective=CombinedObjective(),
        config=config,
        output_dir=tmp_path,
    )
    return best, model, _history(tmp_path)


class TestItRunsAndRecords:
    def test_it_returns_a_loadable_checkpoint(self, tmp_path: Path) -> None:
        best, _, _ = _run([MIDDLING, PERFECT], tmp_path)
        assert best.exists()
        assert "model_state" in torch.load(best, map_location="cpu")

    def test_every_epoch_is_recorded(self, tmp_path: Path) -> None:
        _, _, history = _run([MIDDLING, PERFECT, CHANCE], tmp_path)
        assert len(history) == 3
        assert {"epoch", "train_loss", "val_roc_auc"} <= set(history[0])

    def test_both_loss_components_are_logged_separately(self, tmp_path: Path) -> None:
        """#11: a total that improves while classification worsens is the auxiliary term
        taking over, and that is invisible if only the total is kept."""
        _, _, history = _run([PERFECT], tmp_path)
        assert {"train_classification", "train_anatomy"} <= set(history[0])


class TestEarlyStoppingWatchesRocAuc:
    def test_the_best_checkpoint_is_the_best_validation_auc(self, tmp_path: Path) -> None:
        best, _, history = _run([MIDDLING, PERFECT, CHANCE], tmp_path)
        recorded = [float(row["val_roc_auc"]) for row in history]
        assert recorded.index(max(recorded)) == 1
        assert torch.load(best, map_location="cpu")["epoch"] == 1

    def test_it_stops_after_patience_without_improvement(self, tmp_path: Path) -> None:
        _, _, history = _run([PERFECT] + [CHANCE] * 8, tmp_path)
        # Best at epoch 0, then patience 2 -> epochs 1 and 2, then stop.
        assert len(history) == 3

    def test_it_watches_auc_not_loss(self, tmp_path: Path) -> None:
        """The silent one.

        Validation loss keeps falling while ranking stays at chance — a model growing
        confident about nothing. Stopping on loss would run to the budget and keep the
        last checkpoint; stopping on ROC-AUC halts and keeps epoch 0.
        """
        # Scores pull apart a little further every epoch: ranking is already perfect
        # from epoch 1, so AUC is flat at 1.0 while BCE keeps falling. A loop watching
        # loss sees an improvement every single epoch and runs the full budget.
        falling_loss_flat_auc = [[0.5, 0.5, 0.5, 0.5]] + [
            [0.5 - k * 0.04, 0.5 - k * 0.04, 0.5 + k * 0.04, 0.5 + k * 0.04] for k in range(1, 10)
        ]
        _, _, history = _run(falling_loss_flat_auc, tmp_path)
        assert len(history) < len(falling_loss_flat_auc)

    def test_a_single_class_validation_split_does_not_crash_the_run(self, tmp_path: Path) -> None:
        """ROC-AUC is NaN there. A NaN must count as "no improvement", never as a best."""
        model = _ScriptedModel([PERFECT, PERFECT])
        best = train(
            model=model,
            train_loader=_loader([_batch([1, 1, 1, 1])]),
            val_loader=_loader([_batch([1, 1, 1, 1])]),
            objective=CombinedObjective(),
            config=TrainingConfig(max_epochs=2, mixed_precision=False, batch_size=1),
            output_dir=tmp_path,
        )
        assert best.exists()
        # No epoch was measurable, so none may be recorded as the best. The fallback
        # checkpoint marks that: treating NaN as a win would checkpoint a model that
        # nothing was measured on and report it as the selected one.
        assert torch.load(best, map_location="cpu")["epoch"] == -1


class TestGradientAccumulation:
    def test_accumulating_matches_one_larger_step(self, tmp_path: Path) -> None:
        """Four micro-batches accumulated must move the weight the same distance as one
        batch of the same total size. Stepping per micro-batch moves it four times."""
        quarters = [_batch([0]), _batch([0]), _batch([1]), _batch([1])]
        whole = [_batch(LABELS)]

        def final_weight(batches: list[SequenceBatch], accumulate: int) -> float:
            model = _ScriptedModel([PERFECT])
            train(
                model=model,
                train_loader=_loader(batches),
                val_loader=_loader([_batch(LABELS)]),
                objective=CombinedObjective(),
                config=TrainingConfig(
                    max_epochs=1,
                    mixed_precision=False,
                    accumulate_grad_batches=accumulate,
                    learning_rate=0.1,
                    weight_decay=0.0,
                ),
                output_dir=tmp_path / f"acc{accumulate}",
            )
            return float(model.weight.detach())

        assert final_weight(quarters, 4) == pytest.approx(final_weight(whole, 1), abs=2e-3)

    def test_a_final_partial_group_still_updates_the_weights(self, tmp_path: Path) -> None:
        """An epoch whose batch count is not a multiple of the accumulation factor
        leaves a partial group. Discarding it means the last sequences of every epoch
        never reach the weights — and with one batch and a factor of four, nothing does."""
        model = _ScriptedModel([PERFECT], train_logit=0.3)
        before = float(model.weight.detach())
        train(
            model=model,
            train_loader=_loader([_batch(LABELS)]),
            val_loader=_loader([_batch(LABELS)]),
            objective=CombinedObjective(),
            config=TrainingConfig(
                max_epochs=1,
                mixed_precision=False,
                accumulate_grad_batches=4,
                learning_rate=0.1,
            ),
            output_dir=tmp_path,
        )
        assert float(model.weight.detach()) != before


class _SpyObjective(CombinedObjective):
    """Records the anatomy targets it was handed, so the loop's wiring is observable."""

    def __init__(self) -> None:
        super().__init__(anatomy_weight=1.0)
        self.seen: list[torch.Tensor] = []

    def forward(  # type: ignore[override]
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        anatomy_prediction: torch.Tensor | None = None,
        anatomy_target: torch.Tensor | None = None,
        anatomy_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if anatomy_target is not None:
            self.seen.append(anatomy_target.detach().clone())
        return super().forward(logits, labels, anatomy_prediction, anatomy_target, anatomy_mask)


class _AnatomyModel(_ScriptedModel):
    """A scripted model that also emits an anatomy prediction while training."""

    def forward(self, batch: SequenceBatch) -> dict[str, torch.Tensor]:
        out = super().forward(batch)
        if self.training:
            # On the parameter's device, not whatever the default device happens to be —
            # a real AnatomyHead's nn.Linear output always follows its input this way, so
            # this double must too, or it exercises a device mismatch no real model can
            # produce rather than the loop's own behavior.
            out["anatomy"] = torch.zeros(
                batch.labels.shape[0], 2, requires_grad=True, device=self.weight.device
            )
        return out


def _record(subject: str, a: float, b: float) -> VisitSequence:
    """A one-visit training record carrying known anatomy targets."""
    visit = Visit(
        subject_id=SubjectId(subject),
        session_id=SessionId(f"{subject}_d0000"),
        days_from_entry=0,
        scan_path=Path("/nonexistent/synthetic"),
        label=Label.COGNITIVELY_NORMAL,
        anatomy_targets={"a_mm3": a, "b_mm3": b},
    )
    return VisitSequence(subject_id=SubjectId(subject), visits=(visit,))


class TestAnatomyStandardizationUsesTrainingStatisticsOnly:
    """#11: targets standardized with training-partition statistics, and nothing else.

    The loop fits the scaler itself from ``train_loader.dataset.sequences``, so the
    statistics come from the training partition by construction. These tests make the
    fit *observable*: the batch the loop trains on is deliberately unlike the training
    records, so a scaler fitted on the batch — or on anything wider than the training
    records — produces a different number from the correct one.
    """

    # Training records: a in {0, 2}, b in {0, 20}  ->  mean (1, 10), population std (1, 10).
    TRAINING: ClassVar[tuple[VisitSequence, ...]] = (
        _record("S0", 0.0, 0.0),
        _record("S1", 2.0, 20.0),
    )

    @staticmethod
    def _batch_with_targets(value_a: float, value_b: float) -> SequenceBatch:
        raw = _batch(LABELS)
        return SequenceBatch(
            **{
                **vars(raw),
                "anatomy_targets": torch.tensor([[value_a, value_b]] * 4),
                "anatomy_mask": torch.ones(4, dtype=torch.bool),
            }
        )

    def _run(self, tmp_path: Path, **kwargs: object) -> _SpyObjective:
        objective = _SpyObjective()
        train(
            model=_AnatomyModel([PERFECT]),
            train_loader=_loader([self._batch_with_targets(4.0, 40.0)], list(self.TRAINING)),
            val_loader=_loader([_batch(LABELS)]),
            objective=objective,
            config=TrainingConfig(max_epochs=1, mixed_precision=False),
            output_dir=tmp_path,
            **kwargs,  # type: ignore[arg-type]
        )
        return objective

    def test_the_statistics_are_the_training_records_not_the_batch(self, tmp_path: Path) -> None:
        """Worked by hand: (4 - 1) / 1 = 3 and (40 - 10) / 10 = 3.

        Fitted on the batch instead, every row is identical, the spread is zero, and the
        scaler centres them to 0. So 3 and 0 are the two answers, and only the correct
        fit gives 3.
        """
        seen = self._run(tmp_path, standardize_anatomy=True).seen
        assert seen, "the objective never received anatomy targets"
        # train() picks CUDA when it's available (it is, on this machine); the loop's
        # device choice is not what this test is about, so only the values are compared.
        torch.testing.assert_close(seen[0].cpu(), torch.full((4, 2), 3.0))

    def test_the_fitted_statistics_travel_with_the_checkpoint(self, tmp_path: Path) -> None:
        """So the constants a reported run used are recoverable after the fact."""
        self._run(tmp_path, standardize_anatomy=True)
        state = torch.load(tmp_path / "best.pt", map_location="cpu")["anatomy_scaler"]
        assert state == {"mean": [1.0, 10.0], "scale": [1.0, 10.0]}

    def test_without_standardization_the_raw_targets_pass_through(self, tmp_path: Path) -> None:
        """So the first test cannot pass on a loop that zeroes or rescales everything."""
        torch.testing.assert_close(
            self._run(tmp_path).seen[0].cpu(), torch.tensor([[4.0, 40.0]] * 4)
        )

    def test_a_training_dataset_without_records_is_refused(self, tmp_path: Path) -> None:
        """Fitting from anything other than the training records would reopen the leak
        this design closes, so the loop refuses rather than guessing."""
        with pytest.raises(ValueError, match="sequences"):
            train(
                model=_AnatomyModel([PERFECT]),
                train_loader=_loader([self._batch_with_targets(4.0, 40.0)]),
                val_loader=_loader([_batch(LABELS)]),
                objective=_SpyObjective(),
                config=TrainingConfig(max_epochs=1, mixed_precision=False),
                output_dir=tmp_path,
                standardize_anatomy=True,
            )

    def test_the_scaler_is_never_accepted_from_outside(self) -> None:
        """The structural half. A parameter that took a pre-fitted scaler would let a
        caller fit it on the full cohort, and the loop could not tell."""
        import inspect

        assert "anatomy_scaler" not in inspect.signature(train).parameters


@pytest.mark.requires_gpu
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="exercises the model/target/mask device agreement on CUDA"
)
class TestAnatomyStandardizationOnCuda:
    """Arm PB moves the whole batch to CUDA before the objective ever sees it (#8), so
    the anatomy term's prediction, standardized target, and mask must already agree on
    device by the time they reach :class:`CombinedObjective`. CPU-only runs can't catch
    a head that drifts from that — this is the counterpart to ``TestMixedPrecisionOnCuda``
    for the anatomy path."""

    def test_the_run_trains_and_the_fitted_statistics_are_unaffected_by_device(
        self, tmp_path: Path
    ) -> None:
        objective = _SpyObjective()
        train(
            model=_AnatomyModel([PERFECT]),
            train_loader=_loader(
                [
                    TestAnatomyStandardizationUsesTrainingStatisticsOnly._batch_with_targets(
                        4.0, 40.0
                    )
                ],
                list(TestAnatomyStandardizationUsesTrainingStatisticsOnly.TRAINING),
            ),
            val_loader=_loader([_batch(LABELS)]),
            objective=objective,
            config=TrainingConfig(max_epochs=1, mixed_precision=False),
            output_dir=tmp_path,
            standardize_anatomy=True,
            device=torch.device("cuda"),
        )
        assert objective.seen, "the objective never received anatomy targets"
        torch.testing.assert_close(objective.seen[0].cpu(), torch.full((4, 2), 3.0))


class TestEarlyStoppingNeedsAThresholdFreeMetric:
    """#4 and #8 meet here: thresholds are chosen on validation subjects *after*
    training, so nothing threshold-dependent can be watched during it."""

    @pytest.mark.parametrize("metric", ["balanced_accuracy", "sensitivity", "macro_f1"])
    def test_a_threshold_dependent_metric_is_refused(self, metric: str, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="threshold"):
            _run([PERFECT], tmp_path, early_stopping_metric=metric)

    def test_it_is_refused_before_any_training_happens(self, tmp_path: Path) -> None:
        """Failing after an epoch would cost a GPU-hour to report a config typo."""
        with pytest.raises(ValueError):
            _run([PERFECT], tmp_path, early_stopping_metric="balanced_accuracy")
        assert not (tmp_path / "history.csv").exists()


class TestMixedPrecision:
    def test_requesting_it_on_cpu_completes_without_pretending_to_be_on(
        self, tmp_path: Path
    ) -> None:
        """The path every laptop takes. AMP is a CUDA feature; asking for it on CPU must
        run normally rather than crash or silently claim to have used it."""
        best, _, history = _run([PERFECT], tmp_path, mixed_precision=True)
        assert best.exists() and len(history) == 1


@pytest.mark.requires_gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="mixed precision is a CUDA path")
class TestMixedPrecisionOnCuda:
    """#8: "Mixed precision and gradient accumulation work."

    Accumulation is proven on CPU above. Mixed precision cannot be: autocast and the
    GradScaler are CUDA paths, and on CPU the loop deliberately disables them. So this
    runs only where a GPU exists — CI and `make test` both exclude `requires_gpu` — and
    it is the test that has to pass before arms PA and PB are trained for the report.
    """

    def test_a_run_with_mixed_precision_trains_and_stays_finite(self, tmp_path: Path) -> None:
        model = _ScriptedModel([PERFECT], train_logit=0.3)
        best = train(
            model=model,
            train_loader=_loader([_batch(LABELS)]),
            val_loader=_loader([_batch(LABELS)]),
            objective=CombinedObjective(),
            config=TrainingConfig(max_epochs=1, mixed_precision=True, accumulate_grad_batches=2),
            output_dir=tmp_path,
            device=torch.device("cuda"),
        )
        history = _history(tmp_path)
        assert best.exists()
        assert all(math.isfinite(float(row["train_loss"])) for row in history)
        assert next(model.parameters()).device.type == "cuda"


class TestAnEmptyEpochIsAnError:
    def test_a_training_loader_that_yields_nothing_is_refused(self, tmp_path: Path) -> None:
        """With drop_last=True a partition smaller than one batch vanishes entirely.
        The run would otherwise complete every epoch, update nothing, and report a
        perfectly ordinary untrained model."""
        with pytest.raises(ValueError, match="no batches"):
            train(
                model=_ScriptedModel([PERFECT]),
                train_loader=_loader([]),
                val_loader=_loader([_batch(LABELS)]),
                objective=CombinedObjective(),
                config=TrainingConfig(max_epochs=1, mixed_precision=False),
                output_dir=tmp_path,
            )


class TestProvenanceIsWrittenAtRunStart:
    """ADR-0008, and the reason provenance is captured before training rather than
    recorded with the results."""

    @staticmethod
    def _record() -> RunProvenance:
        return RunProvenance(
            run_id="r1",
            experiment="baseline_single_scan",
            git_commit="a" * 40,
            git_dirty=False,
            seed=7,
            timestamp="2026-11-23T00:00:00+00:00",
            manifest_path="cohort.parquet",
            python_version="3.11.0",
            platform="test",
        )

    def test_it_lands_before_the_first_batch(self, tmp_path: Path) -> None:
        train(
            model=_ScriptedModel([PERFECT]),
            train_loader=_loader([_batch(LABELS)]),
            val_loader=_loader([_batch(LABELS)]),
            objective=CombinedObjective(),
            config=TrainingConfig(max_epochs=1, mixed_precision=False),
            output_dir=tmp_path,
            provenance=self._record(),
        )
        assert json.loads((tmp_path / "provenance.json").read_text())["seed"] == 7

    def test_a_crashed_run_still_leaves_its_record(self, tmp_path: Path) -> None:
        """The whole point. A record written at the end only ever describes runs that
        succeeded, which are the ones least in need of explaining."""

        class _Exploding(_ScriptedModel):
            def forward(self, batch: SequenceBatch) -> dict[str, torch.Tensor]:
                raise RuntimeError("CUDA out of memory")

        with pytest.raises(RuntimeError, match="out of memory"):
            train(
                model=_Exploding([PERFECT]),
                train_loader=_loader([_batch(LABELS)]),
                val_loader=_loader([_batch(LABELS)]),
                objective=CombinedObjective(),
                config=TrainingConfig(max_epochs=1, mixed_precision=False),
                output_dir=tmp_path,
                provenance=self._record(),
            )
        assert (tmp_path / "provenance.json").exists()


class TestReproducibility:
    def test_the_same_seed_gives_the_same_weights(self, tmp_path: Path) -> None:
        def run(where: str) -> float:
            torch.manual_seed(0)
            model = _ScriptedModel([MIDDLING, PERFECT], train_logit=0.3)
            train(
                model=model,
                train_loader=_loader([_batch(LABELS)]),
                val_loader=_loader([_batch(LABELS)]),
                objective=CombinedObjective(),
                config=TrainingConfig(max_epochs=2, mixed_precision=False, seed=7),
                output_dir=tmp_path / where,
            )
            return float(model.weight.detach())

        assert run("a") == run("b")


class _StochasticModel(nn.Module):
    """A model whose training step draws from the global RNG.

    If a resumed run failed to restore RNG state, this draw would differ from the
    uninterrupted run's at the exact epoch training resumes, and the two runs' final
    weights would diverge — which is what makes RNG continuity an observable property
    of :class:`TestResumability` rather than an unverified hope.
    """

    def __init__(self, train_logit: float = 0.0) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(train_logit))

    def forward(self, batch: SequenceBatch) -> dict[str, torch.Tensor]:
        n = batch.labels.shape[0]
        if self.training:
            # Bernoulli(0.5) * 2 has mean 1, so this does not bias the loss on average —
            # it only makes which draw the gradient saw depend on the RNG stream.
            draw = torch.bernoulli(torch.full((n,), 0.5, device=self.weight.device)) * 2.0
            return {"logits": self.weight.expand(n) * draw}
        return {"logits": torch.tensor(PERFECT, device=self.weight.device).logit().clamp(-20, 20)}


class _CrashAfterNTrainingSteps(_StochasticModel):
    """Raises once its training-mode forward has run more than ``crash_after`` times.

    Simulates a process killed partway through a *fixed* budget — the budget itself
    never changes, only whether the process survives to the end of it — rather than a
    run that was deliberately asked for fewer epochs. The crash lands inside the
    forward pass, before that epoch's RNG draw or weight update, matching what an
    actual kill mid-step leaves behind: the prior epoch's checkpoint, untouched.
    """

    def __init__(self, crash_after: int, train_logit: float = 0.0) -> None:
        super().__init__(train_logit)
        self.crash_after = crash_after
        self.calls = 0

    def forward(self, batch: SequenceBatch) -> dict[str, torch.Tensor]:
        if self.training:
            self.calls += 1
            if self.calls > self.crash_after:
                raise RuntimeError("simulated interruption")
        return super().forward(batch)


class TestResumability:
    """#38 Part 3: resume from ``artifacts/last.pt`` reproduces an uninterrupted run."""

    @staticmethod
    def _config(max_epochs: int = 5, **overrides: object) -> TrainingConfig:
        settings: dict[str, object] = {
            "max_epochs": max_epochs,
            "mixed_precision": False,
            "batch_size": 1,
            "accumulate_grad_batches": 1,
            "early_stopping_patience": 1000,
            "learning_rate": 0.1,
        }
        settings.update(overrides)
        return TrainingConfig(**settings)  # type: ignore[arg-type]

    @pytest.fixture(autouse=True)
    def _clean_checkout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Resume marks a run dirty on a dirty checkout; pin the checkout state so these
        # tests do not depend on whether the developer's tree has uncommitted edits.
        monkeypatch.setattr("oasis_dl.training.loop.git_is_dirty", lambda: False)

    @staticmethod
    def _shuffled_batches() -> DataLoader[SequenceBatch]:
        # Several batches, shuffled each epoch: the order is drawn from torch's global
        # RNG, so a resume that failed to restore it would see a different order.
        batches = [_batch([0, 1]), _batch([1, 0, 1]), _batch([0, 0, 1, 1])]
        return DataLoader(_Batches(batches), batch_size=None, shuffle=True)

    def test_an_interrupted_and_resumed_run_matches_an_uninterrupted_one(
        self, tmp_path: Path
    ) -> None:
        # Validation is always perfect, so epoch 0 is the best and patience 3 stops the
        # run after epoch 3. The crash lands after epoch 1, when the early-stopping
        # counter is already 1: a resume that reset it would train one epoch too many.
        config = self._config(10, early_stopping_patience=3)
        batches_per_epoch = 3

        torch.manual_seed(123)
        reference = _StochasticModel(train_logit=0.3)
        train(
            model=reference,
            train_loader=self._shuffled_batches(),
            val_loader=_loader([_batch(LABELS)]),
            objective=CombinedObjective(),
            config=config,
            output_dir=tmp_path / "uninterrupted",
        )

        torch.manual_seed(123)
        run_dir = tmp_path / "resumed"
        # The "interruption": killed partway through the same budget the reference run
        # completed in one pass, after checkpointing 2 epochs.
        crashing = _CrashAfterNTrainingSteps(crash_after=2 * batches_per_epoch, train_logit=0.3)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            train(
                model=crashing,
                train_loader=self._shuffled_batches(),
                val_loader=_loader([_batch(LABELS)]),
                objective=CombinedObjective(),
                config=config,
                output_dir=run_dir,
            )
        assert (run_dir / "artifacts" / "last.pt").exists()
        assert len(_history(run_dir)) == 2

        # A second process: a fresh model, same config, resumed from the checkpoint the
        # first one left — not the same Python object, since a real restart would not
        # have one either. The global RNG is deliberately left wherever the crash put
        # it; restoring it is the checkpoint's job.
        resumed = _StochasticModel(train_logit=0.3)
        train(
            model=resumed,
            train_loader=self._shuffled_batches(),
            val_loader=_loader([_batch(LABELS)]),
            objective=CombinedObjective(),
            config=config,
            output_dir=run_dir,
            resume=True,
        )

        torch.testing.assert_close(reference.weight.detach().cpu(), resumed.weight.detach().cpu())
        assert len(_history(tmp_path / "uninterrupted")) == 4
        assert _history(run_dir) == _history(tmp_path / "uninterrupted")

    def test_resuming_an_early_stopped_run_trains_nothing(self, tmp_path: Path) -> None:
        """A run that already stopped early must not train past its stop on resume, and
        must not overwrite its best checkpoint."""
        config = self._config(10, early_stopping_patience=2)
        best = train(
            model=_StochasticModel(),
            train_loader=_loader([_batch(LABELS)]),
            val_loader=_loader([_batch(LABELS)]),
            objective=CombinedObjective(),
            config=config,
            output_dir=tmp_path,
        )
        history = _history(tmp_path)
        best_bytes = best.read_bytes()
        assert len(history) == 3

        train(
            model=_StochasticModel(),
            train_loader=_loader([_batch(LABELS)]),
            val_loader=_loader([_batch(LABELS)]),
            objective=CombinedObjective(),
            config=config,
            output_dir=tmp_path,
            resume=True,
        )
        assert _history(tmp_path) == history
        assert best.read_bytes() == best_bytes

    def test_a_history_row_past_the_checkpoint_is_not_recorded_twice(self, tmp_path: Path) -> None:
        """A crash between writing an epoch's history row and its last.pt leaves a row
        the checkpoint does not cover. That epoch runs again on resume; its row must
        not appear twice."""
        config = self._config(4)
        crashing = _CrashAfterNTrainingSteps(crash_after=2)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            train(
                model=crashing,
                train_loader=_loader([_batch(LABELS)]),
                val_loader=_loader([_batch(LABELS)]),
                objective=CombinedObjective(),
                config=config,
                output_dir=tmp_path,
            )
        history_path = tmp_path / "history.csv"
        rows = history_path.read_text().splitlines()
        stale = rows[-1].split(",", 1)[1]
        history_path.write_text("\n".join([*rows, f"2.0,{stale}"]) + "\n")

        train(
            model=_StochasticModel(),
            train_loader=_loader([_batch(LABELS)]),
            val_loader=_loader([_batch(LABELS)]),
            objective=CombinedObjective(),
            config=config,
            output_dir=tmp_path,
            resume=True,
        )
        assert [float(row["epoch"]) for row in _history(tmp_path)] == [0.0, 1.0, 2.0, 3.0]

    def test_a_model_or_data_config_change_is_refused(self, tmp_path: Path) -> None:
        """The loop's own settings are not the whole run: a changed architecture, cohort
        or loss weight must be refused too, via the resolved run config."""
        crashing = _CrashAfterNTrainingSteps(crash_after=1)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            train(
                model=crashing,
                train_loader=_loader([_batch(LABELS)]),
                val_loader=_loader([_batch(LABELS)]),
                objective=CombinedObjective(),
                config=self._config(5),
                output_dir=tmp_path,
                run_config={"model": {"dropout": 0.1}, "data": {"manifest_path": "a.csv"}},
            )
        with pytest.raises(ValueError, match=r"model\.dropout"):
            train(
                model=_StochasticModel(),
                train_loader=_loader([_batch(LABELS)]),
                val_loader=_loader([_batch(LABELS)]),
                objective=CombinedObjective(),
                config=self._config(5),
                output_dir=tmp_path,
                resume=True,
                run_config={"model": {"dropout": 0.2}, "data": {"manifest_path": "a.csv"}},
            )

    def test_resuming_on_a_dirty_checkout_marks_the_run_dirty(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The commit check cannot see uncommitted edits. A run started clean and resumed
        dirty must not be reported as reproducible from its commit (ADR-0008)."""
        record = TestProvenanceIsWrittenAtRunStart._record()
        assert not record.git_dirty
        crashing = _CrashAfterNTrainingSteps(crash_after=1)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            train(
                model=crashing,
                train_loader=_loader([_batch(LABELS)]),
                val_loader=_loader([_batch(LABELS)]),
                objective=CombinedObjective(),
                config=self._config(3),
                output_dir=tmp_path,
                provenance=record,
            )
        monkeypatch.setattr("oasis_dl.training.loop.git_is_dirty", lambda: True)
        with pytest.warns(UserWarning, match="dirty checkout"):
            train(
                model=_StochasticModel(),
                train_loader=_loader([_batch(LABELS)]),
                val_loader=_loader([_batch(LABELS)]),
                objective=CombinedObjective(),
                config=self._config(3),
                output_dir=tmp_path,
                resume=True,
            )
        assert json.loads((tmp_path / "provenance.json").read_text())["git_dirty"] is True

    def test_resuming_with_no_checkpoint_starts_fresh(self, tmp_path: Path) -> None:
        """``resume=True`` on a run that never checkpointed is just a fresh run."""
        best = train(
            model=_ScriptedModel([PERFECT, PERFECT]),
            train_loader=_loader([_batch(LABELS)]),
            val_loader=_loader([_batch(LABELS)]),
            objective=CombinedObjective(),
            config=self._config(2),
            output_dir=tmp_path,
            resume=True,
        )
        assert best.exists()
        assert len(_history(tmp_path)) == 2

    def test_a_config_change_is_refused(self, tmp_path: Path) -> None:
        run_dir = tmp_path / "run"
        crashing = _CrashAfterNTrainingSteps(crash_after=1)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            train(
                model=crashing,
                train_loader=_loader([_batch(LABELS)]),
                val_loader=_loader([_batch(LABELS)]),
                objective=CombinedObjective(),
                config=self._config(5),
                output_dir=run_dir,
            )
        with pytest.raises(ValueError, match="config changed"):
            train(
                model=_StochasticModel(),
                train_loader=_loader([_batch(LABELS)]),
                val_loader=_loader([_batch(LABELS)]),
                objective=CombinedObjective(),
                config=self._config(5, learning_rate=0.05),
                output_dir=run_dir,
                resume=True,
            )

    def test_a_commit_change_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run_dir = tmp_path / "run"
        monkeypatch.setattr("oasis_dl.training.loop.git_commit", lambda: "a" * 40)
        crashing = _CrashAfterNTrainingSteps(crash_after=1)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            train(
                model=crashing,
                train_loader=_loader([_batch(LABELS)]),
                val_loader=_loader([_batch(LABELS)]),
                objective=CombinedObjective(),
                config=self._config(5),
                output_dir=run_dir,
            )

        monkeypatch.setattr("oasis_dl.training.loop.git_commit", lambda: "b" * 40)
        with pytest.raises(ValueError, match="commit"):
            train(
                model=_StochasticModel(),
                train_loader=_loader([_batch(LABELS)]),
                val_loader=_loader([_batch(LABELS)]),
                objective=CombinedObjective(),
                config=self._config(5),
                output_dir=run_dir,
                resume=True,
            )

    def test_provenance_is_not_rewritten_on_resume(self, tmp_path: Path) -> None:
        """A resumed run is the same run continuing; its start-of-run record should
        keep describing when it actually started, not when it was resumed."""
        run_dir = tmp_path / "run"
        first_record = TestProvenanceIsWrittenAtRunStart._record()
        crashing = _CrashAfterNTrainingSteps(crash_after=1)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            train(
                model=crashing,
                train_loader=_loader([_batch(LABELS)]),
                val_loader=_loader([_batch(LABELS)]),
                objective=CombinedObjective(),
                config=self._config(5),
                output_dir=run_dir,
                provenance=first_record,
            )

        from dataclasses import replace

        # Deliberately a different record — if resuming rewrote it, the file would
        # show this timestamp instead of the one the run actually started at.
        later_record = replace(first_record, timestamp="2026-12-01T00:00:00+00:00")
        train(
            model=_StochasticModel(),
            train_loader=_loader([_batch(LABELS)]),
            val_loader=_loader([_batch(LABELS)]),
            objective=CombinedObjective(),
            config=self._config(5),
            output_dir=run_dir,
            resume=True,
            provenance=later_record,
        )
        recorded = json.loads((run_dir / "provenance.json").read_text())
        assert recorded["timestamp"] == first_record.timestamp


class TestEvaluateSplit:
    def test_it_returns_labels_scores_and_subjects(self) -> None:
        model = _ScriptedModel([PERFECT]).eval()
        labels, scores, subjects = evaluate_split(model, _loader([_batch(LABELS)]))
        assert labels == LABELS
        assert len(scores) == 4 and all(0.0 <= s <= 1.0 for s in scores)
        assert subjects == ["S0", "S1", "S2", "S3"]

    def test_scores_are_probabilities_not_logits(self) -> None:
        """compute_metrics takes a score for the impaired class; a raw logit would make
        any fixed threshold mean something different per arm."""
        model = _ScriptedModel([[0.01, 0.99, 0.5, 0.5]]).eval()
        _, scores, _ = evaluate_split(model, _loader([_batch(LABELS)]))
        assert min(scores) >= 0.0 and max(scores) <= 1.0

    def test_it_leaves_the_model_in_eval_mode(self) -> None:
        """A loop that forgets this trains the next epoch with dropout disabled."""
        model = _ScriptedModel([PERFECT])
        model.train()
        evaluate_split(model, _loader([_batch(LABELS)]))
        assert not model.training


class TestClassWeighting:
    def test_the_weight_is_the_negative_to_positive_ratio(self) -> None:
        """76/24 cohort -> about 3.2. Computed from the training partition only;
        counting the full cohort would leak test composition into the objective."""
        assert pos_weight_from_labels([0] * 76 + [1] * 24) == pytest.approx(76 / 24)

    def test_a_balanced_partition_needs_no_weight(self) -> None:
        assert pos_weight_from_labels([0, 0, 1, 1]) == pytest.approx(1.0)

    def test_a_partition_with_no_impaired_subjects_is_refused(self) -> None:
        """Returning inf would silently make the loss ignore every negative."""
        with pytest.raises(ValueError):
            pos_weight_from_labels([0, 0, 0])
