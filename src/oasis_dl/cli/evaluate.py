"""Evaluate a trained arm on the held-out test subjects.

``make evaluate EXP=proposed_b_anatomy``

This is the only place the test partition is read, and it is read once per arm after
that arm's training and tuning are complete. The threshold comes from the validation
partition and is applied unchanged (docs/protocol/evaluation.md).
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Sequence
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

from oasis_dl.cli import CONFIG_PATH
from oasis_dl.cli._common import build_model, make_loader, partitioned_sequences
from oasis_dl.evaluation.bootstrap import ConfidenceInterval, bootstrap_metrics
from oasis_dl.evaluation.metrics import aggregate_by_subject, compute_metrics, select_threshold
from oasis_dl.evaluation.reporting import RESULTS_FILENAME, write_run_results
from oasis_dl.training.loop import ARTIFACTS_DIRNAME, evaluate_split
from oasis_dl.types import Partition
from oasis_dl.utils.provenance import git_commit, git_is_dirty

log = logging.getLogger(__name__)

PREDICTIONS_FILENAME = "test_predictions.csv"


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="config")
def main(cfg: DictConfig) -> None:
    """Score the test partition, bootstrap over subjects, write the results table.

    Reports per-visit and per-subject aggregations. They diverge when visit count
    correlates with label; when they do, both go in the report rather than whichever
    one reads better.
    """
    checkpoint = Path(cfg.evaluation.checkpoint_path)
    log.info("evaluating %s from %s", cfg.experiment.name, checkpoint)
    log.info("bootstrap: %s resamples, seed %s", cfg.evaluation.n_resamples, cfg.evaluation.seed)

    arm = str(cfg.experiment.arm)
    run_dir = checkpoint.parent
    results_path = run_dir / RESULTS_FILENAME
    if results_path.exists():
        # Control 3: the test partition is read once per arm. A second evaluation is a
        # second look at test; if one is genuinely needed, deleting the old result is a
        # deliberate, visible act rather than a silent overwrite.
        raise FileExistsError(
            f"{results_path} already exists: this run's test partition has been read. "
            f"Delete it deliberately if a re-evaluation is justified."
        )

    grouped = partitioned_sequences(cfg)

    model, collate = build_model(cfg)
    # weights_only=False: this checkpoint is oasis_dl.training.loop's own best.pt, not
    # a third-party file — see the matching note on _load_last_checkpoint.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state"])
    log.info("loaded checkpoint from epoch %s", state.get("epoch"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = int(cfg.training.batch_size)

    # Validation chooses the threshold. Never the test partition — that is what would
    # turn test into a tuning set.
    val_loader = make_loader(
        grouped[Partition.VAL], collate=collate, batch_size=batch_size, training=False
    )
    val_labels, val_scores, _ = evaluate_split(model, val_loader, device)
    threshold = select_threshold(
        val_labels, val_scores, objective=str(cfg.evaluation.threshold_objective)
    )
    log.info("threshold (%s, from validation): %.4f", cfg.evaluation.threshold_objective, threshold)

    # The one read of the test partition for this arm, after the threshold is fixed.
    test_loader = make_loader(
        grouped[Partition.TEST], collate=collate, batch_size=batch_size, training=False
    )
    labels, scores, subjects = evaluate_split(model, test_loader, device)
    _write_predictions(run_dir / ARTIFACTS_DIRNAME / PREDICTIONS_FILENAME, labels, scores, subjects)

    def bootstrap(
        y_true: Sequence[int], y_score: Sequence[float], ids: Sequence[str]
    ) -> dict[str, ConfidenceInterval]:
        # Resamples subjects, never visits, for both aggregations.
        return bootstrap_metrics(
            y_true,
            y_score,
            ids,
            threshold=threshold,
            n_resamples=int(cfg.evaluation.n_resamples),
            level=float(cfg.evaluation.confidence_level),
            seed=int(cfg.evaluation.seed),
        )

    metrics = compute_metrics(labels, scores, threshold=threshold)
    intervals = bootstrap(labels, scores, subjects)

    per_subject = None
    if bool(cfg.evaluation.report_per_subject):
        subject_labels, subject_scores, subject_ids = aggregate_by_subject(labels, scores, subjects)
        per_subject = (
            compute_metrics(subject_labels, subject_scores, threshold=threshold),
            bootstrap(subject_labels.tolist(), subject_scores.tolist(), subject_ids),
        )

    # Beside provenance.json, where collect_runs reads it: per-visit and per-subject in
    # one record, so both reach the generated table (configs/evaluation/default.yaml).
    path = write_run_results(
        run_dir,
        arm=arm,
        partition="test",
        metrics=metrics,
        n_subjects=len(set(subjects)),
        n_visits=len(labels),
        intervals=intervals,
        per_subject=per_subject,
        evaluation_commit=git_commit(),
        evaluation_dirty=git_is_dirty(),
    )
    log.info("test roc_auc: %s -> %s", intervals["roc_auc"], path)


def _write_predictions(
    path: Path, labels: list[int], scores: list[float], subjects: list[str]
) -> None:
    """One row per test target visit. Under the run's gitignored artifacts/ folder,
    because it carries subject identifiers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject_id", "label", "score"])
        writer.writerows(zip(subjects, labels, scores, strict=True))


if __name__ == "__main__":
    main()
