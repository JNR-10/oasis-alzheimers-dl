"""Evaluate a trained arm on the held-out test subjects.

``make evaluate EXP=proposed_b_anatomy``

This is the only place the test partition is read, and it is read once per arm after
that arm's training and tuning are complete. The threshold comes from the validation
partition and is applied unchanged (docs/protocol/evaluation.md).
"""

from __future__ import annotations

import logging
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

from oasis_dl.cli import CONFIG_PATH
from oasis_dl.cli._common import build_model, make_loader, partition_assignment
from oasis_dl.data.cohort import build_sequences
from oasis_dl.data.splits import assign_sequences, check_no_leakage
from oasis_dl.data.visits import visits_from_manifest
from oasis_dl.evaluation.bootstrap import bootstrap_metrics
from oasis_dl.evaluation.metrics import aggregate_by_subject, compute_metrics, select_threshold
from oasis_dl.evaluation.reporting import write_run_results
from oasis_dl.training.loop import evaluate_split
from oasis_dl.types import Partition

log = logging.getLogger(__name__)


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
    manifest_path = Path(cfg.data.manifest_path)

    visits = visits_from_manifest(manifest_path)
    sequences = build_sequences(visits, max_length=int(cfg.data.max_sequence_length))
    assignment = partition_assignment(manifest_path)
    grouped = assign_sequences(sequences, assignment)
    check_no_leakage(grouped)

    model, collate = build_model(cfg)
    # weights_only=False: this checkpoint is oasis_dl.training.loop's own best.pt, not
    # a third-party file — see the matching note on _load_last_checkpoint.
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state"])
    log.info("loaded checkpoint from epoch %s", state.get("epoch"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Validation chooses the threshold. Never the test partition — that is what would
    # turn test into a tuning set.
    val_loader = make_loader(
        grouped[Partition.VAL], collate=collate, batch_size=int(cfg.training.batch_size),
        training=False,
    )
    val_labels, val_scores, _ = evaluate_split(model, val_loader, device)
    threshold = select_threshold(
        val_labels, val_scores, objective=str(cfg.evaluation.threshold_objective)
    )
    log.info("threshold (%s, from validation): %.4f", cfg.evaluation.threshold_objective, threshold)

    # The one read of the test partition for this arm, after the threshold is fixed.
    test_loader = make_loader(
        grouped[Partition.TEST], collate=collate, batch_size=int(cfg.training.batch_size),
        training=False,
    )
    labels, scores, subjects = evaluate_split(model, test_loader, device)

    n_resamples = int(cfg.evaluation.n_resamples)
    level = float(cfg.evaluation.confidence_level)
    seed = int(cfg.evaluation.seed)
    run_dir = checkpoint.parent

    if bool(cfg.evaluation.report_per_visit):
        metrics = compute_metrics(labels, scores, threshold=threshold)
        intervals = bootstrap_metrics(
            labels, scores, subjects, threshold=threshold,
            n_resamples=n_resamples, level=level, seed=seed,
        )
        path = write_run_results(
            run_dir, arm=arm, partition="test", metrics=metrics,
            n_subjects=len(set(subjects)), n_visits=len(labels), intervals=intervals,
        )
        log.info("per-visit roc_auc: %s -> %s", intervals["roc_auc"], path)

    if bool(cfg.evaluation.report_per_subject):
        subject_labels, subject_scores, subject_ids = aggregate_by_subject(labels, scores, subjects)
        subject_metrics = compute_metrics(subject_labels, subject_scores, threshold=threshold)
        subject_intervals = bootstrap_metrics(
            subject_labels, subject_scores, subject_ids, threshold=threshold,
            n_resamples=n_resamples, level=level, seed=seed,
        )
        # A sibling of the per-visit result, under artifacts/ like every other
        # by-product of a run — not a second provenance-bearing run record.
        path = write_run_results(
            run_dir / "artifacts" / "per_subject", arm=arm, partition="test_per_subject",
            metrics=subject_metrics, n_subjects=len(subject_ids), n_visits=len(subject_ids),
            intervals=subject_intervals,
        )
        log.info("per-subject roc_auc: %s -> %s", subject_intervals["roc_auc"], path)


if __name__ == "__main__":
    main()
