"""Train one arm.

``make train EXP=proposed_b_anatomy``
``python -m oasis_dl.cli.train experiment=proposed_a_longitudinal``

An ablation is a different ``experiment=`` override and nothing else (ADR-0008). If a
comparison needs more than one override to express, the configs are hiding an
uncontrolled difference between the arms.

Reads the train and validation partitions only. The test partition is read once, by
:mod:`oasis_dl.cli.evaluate`, after training and tuning are complete.

Implementation order: seed via :func:`oasis_dl.training.seed.seed_everything`, capture
provenance into the Hydra run directory *before* training starts (this warns on a dirty
checkout itself — see :func:`oasis_dl.utils.provenance.capture`), then build the arm and
train.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from oasis_dl.cli import CONFIG_PATH
from oasis_dl.cli._common import (
    build_model,
    fit_b2_patch_selection,
    make_loader,
    partitioned_sequences,
    trains_anatomy,
)
from oasis_dl.models.sota_3dsctf import ThreeDSCTF
from oasis_dl.training.loop import TrainingConfig, pos_weight_from_labels, train
from oasis_dl.training.losses import CombinedObjective
from oasis_dl.training.seed import seed_everything
from oasis_dl.types import Partition
from oasis_dl.utils.provenance import capture

log = logging.getLogger(__name__)

PATCH_SELECTION_FILENAME = "patch_selection.json"
"""B2's fitted patch origins, beside history.csv. Coordinates only, so committable."""


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="config")
def main(cfg: DictConfig) -> None:
    """Seed, capture provenance, build the arm, train it, record the result."""
    seed_everything(int(cfg.training.seed), deterministic=bool(cfg.training.deterministic))

    output_dir = Path(HydraConfig.get().runtime.output_dir)
    manifest_path = Path(cfg.data.manifest_path)
    arm = str(cfg.experiment.arm)
    log.info("training %s (arm %s) into %s", cfg.experiment.name, arm, output_dir)

    provenance = capture(
        run_id=output_dir.name,
        experiment=str(cfg.experiment.name),
        seed=int(cfg.training.seed),
        manifest_path=manifest_path,
        config=OmegaConf.to_container(cfg, resolve=True),  # type: ignore[arg-type]
    )

    is_pb = trains_anatomy(cfg)
    grouped = partitioned_sequences(cfg, with_anatomy=is_pb)
    log.info(
        "train: %d sequences, val: %d sequences (test held out)",
        len(grouped[Partition.TRAIN]),
        len(grouped[Partition.VAL]),
    )

    model, collate = build_model(cfg)
    if isinstance(model, ThreeDSCTF):
        # Labels choose B2's patches, so they are fitted on training subjects only
        # (ADR-0001, protocol amendment of 2026-12-12) and carried in best.pt as a buffer:
        # evaluation restores them and never refits. Coordinates only, no subject IDs.
        origins = fit_b2_patch_selection(model, grouped[Partition.TRAIN])
        selection = {
            "fitted_on": "train partition target visits",
            "n_sequences": len(grouped[Partition.TRAIN]),
            "patch_size": model.patch_size,
            "patch_stride": model.patch_stride,
            "origins_voxel": origins.tolist(),
        }
        (output_dir / PATCH_SELECTION_FILENAME).write_text(json.dumps(selection, indent=2) + "\n")
        log.info("B2 patch selection fitted on %d training sequences", selection["n_sequences"])

    train_loader = make_loader(
        grouped[Partition.TRAIN],
        collate=collate,
        batch_size=int(cfg.training.batch_size),
        num_workers=int(cfg.training.num_workers),
        training=True,
        load_anatomy_targets=is_pb,
        seed=int(cfg.training.seed),
    )
    val_loader = make_loader(
        grouped[Partition.VAL],
        collate=collate,
        batch_size=int(cfg.training.batch_size),
        training=False,
    )

    pos_weight = None
    if str(cfg.training.class_weighting) == "balanced":
        pos_weight = pos_weight_from_labels(int(s.label) for s in grouped[Partition.TRAIN])
    objective = CombinedObjective(
        anatomy_weight=float(cfg.training.get("anatomy_weight", 0.0)),
        pos_weight=pos_weight,
    )

    training_config = TrainingConfig(
        max_epochs=int(cfg.training.max_epochs),
        learning_rate=float(cfg.training.learning_rate),
        weight_decay=float(cfg.training.weight_decay),
        batch_size=int(cfg.training.batch_size),
        accumulate_grad_batches=int(cfg.training.accumulate_grad_batches),
        mixed_precision=bool(cfg.training.mixed_precision),
        early_stopping_metric=str(cfg.training.early_stopping_metric),
        early_stopping_patience=int(cfg.training.early_stopping_patience),
        seed=int(cfg.training.seed),
    )

    best_path = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        objective=objective,
        config=training_config,
        output_dir=output_dir,
        standardize_anatomy=is_pb,
        provenance=provenance,
        resume=bool(cfg.training.resume),
        run_config=_resume_key(cfg),
    )
    log.info("best checkpoint: %s", best_path)


def _resume_key(cfg: DictConfig) -> dict[str, Any]:
    """Everything that shapes training, for the resume check: the resolved config
    without the ``resume`` switch itself and without the evaluation settings, which
    training never reads."""
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    resolved.pop("evaluation", None)
    training = resolved.get("training")
    if isinstance(training, dict):
        training.pop("resume", None)
    return {str(key): value for key, value in resolved.items()}


if __name__ == "__main__":
    main()
