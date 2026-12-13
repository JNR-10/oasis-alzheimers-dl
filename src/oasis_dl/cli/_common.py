"""Shared between :mod:`oasis_dl.cli.train` and :mod:`oasis_dl.cli.evaluate`.

Building the model from ``cfg`` lives in exactly one place so that evaluation can never
reconstruct an architecture that differs from the one a checkpoint was trained with —
the config is the only description of the model that exists (ADR-0008), and a second
copy of "how to build it from cfg" is a second place that description could drift.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from oasis_dl.data.cohort import build_sequences
from oasis_dl.data.dataset import VisitSequenceDataset, collate_sequences, single_scan_collate
from oasis_dl.data.manifest import read_manifest
from oasis_dl.data.splits import assign_sequences, check_no_leakage
from oasis_dl.data.visits import visits_from_manifest
from oasis_dl.models.arms import LongitudinalModel, SingleScanModel
from oasis_dl.models.encoder import VisitEncoder
from oasis_dl.models.heads import AnatomyHead, ClassificationHead
from oasis_dl.models.sota_3dsctf import ThreeDSCTF, fit_patch_selection
from oasis_dl.models.temporal import TemporalAttention
from oasis_dl.training.seed import seed_worker
from oasis_dl.types import Partition, SubjectId, Visit, VisitSequence

__all__ = [
    "ARM_MODELS",
    "build_b2",
    "build_model",
    "check_arm_model",
    "fit_b2_patch_selection",
    "make_loader",
    "partition_assignment",
    "partitioned_sequences",
    "trains_anatomy",
]

COLLATE = {"single_scan": single_scan_collate, "sequence": collate_sequences}

ARM_MODELS: Mapping[str, str] = {
    "B1": "shared_encoder",
    "PA": "longitudinal_attention",
    "PB": "longitudinal_attention",
    "B2": "sota_3dsctf",
}
"""The model config each arm must compose. PB shares PA's: its difference is the anatomy
head, which PA's config leaves null. An arm missing here has no model yet."""


def partition_assignment(manifest_path: Path) -> dict[SubjectId, Partition]:
    """Subject -> partition, read back from the frozen manifest.

    ``build_cohort`` writes a subject's partition on each of its in-cohort rows and
    leaves it blank on excluded rows (sampled out, or removed by an inclusion rule).
    Blank rows are skipped, so collapsing by subject id here cannot disagree with
    itself.
    """
    frame = read_manifest(manifest_path)
    assignment: dict[SubjectId, Partition] = {}
    for record in frame.to_dict(orient="records"):
        # A sampled-out row's partition is blank, read back by pandas as NaN — not an
        # empty string, so `str(record["partition"])` would otherwise yield "nan".
        if pd.isna(record["partition"]):
            continue
        partition = str(record["partition"]).strip()
        if partition:
            assignment[SubjectId(str(record["subject_id"]))] = Partition(partition)
    return assignment


def trains_anatomy(cfg: DictConfig) -> bool:
    """Whether the arm has an anatomy head (PB). The one place that decides it."""
    return cfg.model.anatomy_head is not None


def partitioned_sequences(
    cfg: DictConfig, *, with_anatomy: bool = False
) -> dict[Partition, list[VisitSequence]]:
    """The frozen manifest as train / val / test sequences, checked for leakage.

    Partitions are read back from the manifest, never redrawn (ADR-0001).

    Args:
        with_anatomy: Attach anatomy targets from ``cfg.data.anatomy_sidecar_path``,
            restricted to the anatomy head's ``target_names``. A visit missing any of
            them carries no targets: the head predicts a fixed vector, and a batch
            cannot mix target sets.

    Raises:
        FileNotFoundError: If ``with_anatomy`` is set and the sidecar does not exist.
            Training PB without targets would silently train PA.
        ValueError: If ``target_names`` is not in sorted order. Batches stack targets in
            sorted key order (``collate_sequences``), so any other order would pair each
            head output with the wrong target.
    """
    manifest_path = Path(cfg.data.manifest_path)
    sidecar = None
    if with_anatomy:
        raw = cfg.data.get("anatomy_sidecar_path")
        sidecar = None if raw is None else Path(str(raw))
        if sidecar is None or not sidecar.is_file():
            raise FileNotFoundError(
                f"anatomy sidecar not found at {sidecar}; build it with "
                f"`python -m oasis_dl.cli.build_anatomy` or set data.anatomy_sidecar_path"
            )
    visits = visits_from_manifest(manifest_path, anatomy_sidecar_path=sidecar)
    if with_anatomy:
        names = [str(name) for name in cfg.model.anatomy_head.target_names]
        if names != sorted(names):
            raise ValueError(
                f"model.anatomy_head.target_names must be sorted, got {names}: batches "
                f"stack targets in sorted key order"
            )
        visits = [_restrict_anatomy(visit, names) for visit in visits]

    sequences = build_sequences(visits, max_length=int(cfg.data.max_sequence_length))
    grouped = assign_sequences(sequences, partition_assignment(manifest_path))
    check_no_leakage(grouped)
    return grouped


def _restrict_anatomy(visit: Visit, names: list[str]) -> Visit:
    targets = visit.anatomy_targets
    if targets is None:
        return visit
    if not all(name in targets for name in names):
        return replace(visit, anatomy_targets=None)
    return replace(visit, anatomy_targets={name: targets[name] for name in names})


def check_arm_model(cfg: DictConfig) -> None:
    """Refuse a config whose model is not the one its arm needs.

    An experiment that forgets ``override /model`` composes the root default,
    ``shared_encoder``, and would train B1's network under another arm's name: a run that
    completes, gets recorded and reads as a result. ``sota_3dsctf`` stood that way until
    2026-12-12.

    Raises:
        ValueError: If the arm has no model in :data:`ARM_MODELS`, or the config composes
            a different model from the one listed.
    """
    arm = str(cfg.experiment.arm)
    model = str(cfg.model.name)
    expected = ARM_MODELS.get(arm)
    if expected is None:
        raise ValueError(
            f"arm {arm} has no model yet (the config composes {model!r}); building it "
            f"would train another arm's network under {arm}'s name"
        )
    if model != expected:
        raise ValueError(f"arm {arm} needs model {expected!r}, but the config composes {model!r}")


def build_b2(cfg: DictConfig) -> ThreeDSCTF:
    """B2 from ``cfg.model``, unfitted: :func:`fit_b2_patch_selection` or a checkpoint
    supplies its patch selection."""
    m = cfg.model
    shape = m.volume_shape
    return ThreeDSCTF(
        volume_shape=(int(shape[0]), int(shape[1]), int(shape[2])),
        patch_size=int(m.patch_size),
        patch_stride=int(m.patch_stride),
        n_patches=int(m.n_patches),
        embedding_dim=int(m.embedding_dim),
        n_transformer_layers=int(m.n_transformer_layers),
        n_heads=int(m.n_heads),
        mlp_ratio=float(m.mlp_ratio),
    )


def fit_b2_patch_selection(model: ThreeDSCTF, train_sequences: list[VisitSequence]) -> torch.Tensor:
    """Fit B2's patch selection on ``train_sequences`` and install it in ``model``.

    The caller passes the training partition and nothing else (ADR-0001, protocol
    amendment of 2026-12-12). Returns the installed ``(n_patches, 3)`` voxel origins.
    """
    origins = fit_patch_selection(
        train_sequences,
        patch_size=model.patch_size,
        stride=model.patch_stride,
        n_patches=model.n_patches,
    )
    model.set_patch_origins(origins)
    return origins


def build_model(
    cfg: DictConfig,
) -> tuple[LongitudinalModel | SingleScanModel | ThreeDSCTF, object]:
    """The arm named by ``cfg.experiment.arm``, and the collate function it reads with.

    Built from ``cfg.model`` and the ``cfg.encoder`` it interpolates, never from a
    second description of the architecture.

    Raises:
        ValueError: If the config's model is not the arm's (:func:`check_arm_model`).
    """
    check_arm_model(cfg)
    if str(cfg.model.name) == "sota_3dsctf":
        return build_b2(cfg), COLLATE[str(cfg.training.collate)]

    encoder_cfg = cfg.model.encoder
    shape = encoder_cfg.volume_shape
    volume_shape: tuple[int, int, int] = (int(shape[0]), int(shape[1]), int(shape[2]))
    encoder = VisitEncoder(
        backbone=str(encoder_cfg.backbone),
        embedding_dim=int(encoder_cfg.embedding_dim),
        in_channels=int(encoder_cfg.in_channels),
        volume_shape=volume_shape,
        pretrained=None if encoder_cfg.pretrained is None else str(encoder_cfg.pretrained),
        checkpoint_path=(
            None if encoder_cfg.checkpoint_path is None else Path(str(encoder_cfg.checkpoint_path))
        ),
    )
    classification_head = ClassificationHead(
        embedding_dim=int(encoder_cfg.embedding_dim),
        dropout=float(cfg.model.classification_head.dropout),
    )
    collate = COLLATE[str(cfg.training.collate)]

    if cfg.model.temporal is None:
        return SingleScanModel(encoder, classification_head), collate

    temporal = TemporalAttention(
        embedding_dim=int(cfg.model.temporal.embedding_dim),
        n_heads=int(cfg.model.temporal.n_heads),
        n_layers=int(cfg.model.temporal.n_layers),
        dropout=float(cfg.model.temporal.dropout),
        elapsed_time_scale_days=float(cfg.model.temporal.elapsed_time_scale_days),
    )
    anatomy_head = None
    if cfg.model.anatomy_head is not None:
        anatomy_head = AnatomyHead(
            embedding_dim=int(encoder_cfg.embedding_dim),
            target_names=tuple(str(name) for name in cfg.model.anatomy_head.target_names),
            hidden_dim=int(cfg.model.anatomy_head.hidden_dim),
        )
    model = LongitudinalModel(encoder, temporal, classification_head, anatomy_head)
    return model, collate


def make_loader(
    sequences: list[VisitSequence],
    *,
    collate: object,
    batch_size: int,
    num_workers: int = 0,
    training: bool,
    load_anatomy_targets: bool = False,
    seed: int = 0,
) -> DataLoader[object]:
    dataset = VisitSequenceDataset(sequences, load_anatomy_targets=load_anatomy_targets, seed=seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        # Training only — see tests/integration/test_arms_train_on_synthetic.py: a
        # partial final batch of one collapses a ResNet's BatchNorm statistics, and
        # validation/test run in eval mode where that is not a concern and every row
        # should be kept.
        drop_last=training,
        collate_fn=collate,  # type: ignore[arg-type]
        num_workers=num_workers,
        worker_init_fn=seed_worker if num_workers > 0 else None,
    )
