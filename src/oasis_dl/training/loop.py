"""The training loop. Shared by every arm.

One loop, so that an arm cannot receive a training budget, an early-stopping rule, or a
schedule that another arm did not. Where an architecture forces a difference, the
difference is recorded in the run and reported (docs/protocol/README.md).
"""

from __future__ import annotations

import csv
import json
import math
import random
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader

from oasis_dl.evaluation.metrics import compute_metrics
from oasis_dl.training.losses import AnatomyTargetScaler
from oasis_dl.utils.provenance import (
    PROVENANCE_FILENAME,
    RunProvenance,
    git_commit,
    git_is_dirty,
)

__all__ = [
    "TrainingConfig",
    "evaluate_split",
    "pos_weight_from_labels",
    "train",
]

HISTORY_FILENAME = "history.csv"
ARTIFACTS_DIRNAME = "artifacts"
LAST_CHECKPOINT_FILENAME = "last.pt"

THRESHOLD_FREE_METRICS = frozenset({"roc_auc"})
"""Metrics early stopping may watch.

Every other metric depends on a threshold, and during training there is none: the
operating point is chosen on validation subjects *after* training (#4). Watching one
mid-training means watching it at an arbitrary 0.5 — a stopping rule tuned to a
threshold that will never be used.
"""
BEST_CHECKPOINT_FILENAME = "best.pt"


def pos_weight_from_labels(labels: Iterable[int]) -> float:
    """Class weight for the impaired class, from the **training** partition only.

    Counting the full cohort would let the test partition's class composition reach the
    objective — a leak that moves every number and that no subject-level check sees,
    because no row crosses a boundary.

    Returns:
        ``n_negative / n_positive``, so 1.0 on a balanced partition.

    Raises:
        ValueError: If either class is absent. Returning ``inf`` would make the loss
            ignore one class entirely while training proceeded normally.
    """
    values = list(labels)
    positives = sum(1 for label in values if int(label) == 1)
    negatives = len(values) - positives
    if positives == 0 or negatives == 0:
        raise ValueError(
            f"training partition has {positives} impaired and {negatives} normal "
            f"subjects; a class weight needs both."
        )
    return negatives / positives


def _grad_scaler(enabled: bool) -> Any:
    """A GradScaler that works across the torch versions this project spans.

    ``torch.cuda.amp.GradScaler`` is the only spelling in torch 2.2 and is deprecated by
    2.15; ``torch.amp.GradScaler`` is the reverse. The repo declares ``torch>=2.2`` and
    CI resolves the newest, so both have to work or the loop is untestable on one of
    them.
    """
    modern = getattr(torch.amp, "GradScaler", None)
    if modern is not None:
        return modern("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


@dataclass
class TrainingConfig:
    """Training hyperparameters.

    Attributes:
        max_epochs: Upper bound; early stopping usually ends the run sooner.
        learning_rate: Initial rate.
        weight_decay: L2 regularization. Matters here — the cohort is small and 3D
            models overfit it readily.
        batch_size: Small by necessity. 3D volumes times sequence length dominate GPU
            memory, which is why mixed precision and gradient accumulation exist below.
        accumulate_grad_batches: Effective batch size multiplier when memory binds.
        mixed_precision: Halves activation memory on supported GPUs.
        early_stopping_patience: Epochs without validation improvement before stopping.
        early_stopping_metric: Watched metric. ROC-AUC rather than loss, since the
            reported comparison is on ROC-AUC and the two can diverge.
        seed: Recorded with the run.
    """

    max_epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 2
    accumulate_grad_batches: int = 8
    mixed_precision: bool = True
    early_stopping_patience: int = 15
    early_stopping_metric: str = "roc_auc"
    seed: int = 42


def train(
    model: nn.Module,
    train_loader: DataLoader[object],
    val_loader: DataLoader[object],
    objective: nn.Module,
    config: TrainingConfig,
    output_dir: Path,
    device: torch.device | None = None,
    standardize_anatomy: bool = False,
    provenance: RunProvenance | None = None,
    resume: bool = False,
    run_config: Mapping[str, Any] | None = None,
) -> Path:
    """Train one arm and return the path of its best checkpoint.

    Early stopping and every other hyperparameter are decided on ``val_loader``. The
    test partition is not touched here at all — it is read once, by
    :mod:`oasis_dl.cli.evaluate`, after training is complete.

    Args:
        standardize_anatomy: Arm PB only. Standardizes anatomy targets with statistics
            fitted **inside this function, from ``train_loader``'s own sequences**
            (ADR-0007). The loop fits the scaler rather than accepting one, because a
            scaler handed in cannot say what it was fitted on — and fitting on the full
            cohort is the quiet leak AGENTS.md names: no row crosses a partition, so no
            split check sees it. Here the only data within reach is the training
            partition, so the wrong fit is not expressible.
        provenance: Written to ``output_dir`` **before the first batch** (ADR-0008), so
            a run that crashes still leaves a record of what was attempted. A record
            written at the end only ever describes runs that succeeded, which are the
            ones least in need of explaining. Not rewritten on resume — a resumed run
            is the same run continuing, and overwriting its start-of-run record with a
            later timestamp would misreport when it actually started. The one exception:
            resuming on a dirty checkout sets its ``git_dirty`` to true, because part of
            the run then came from code that exists nowhere (ADR-0008).
        resume: Continue from ``output_dir/artifacts/last.pt`` if it exists. The
            checkpoint carries the config and commit it was written under; either
            changing is refused rather than silently continued under a budget or a
            codebase the earlier epochs were not trained under. With no checkpoint to
            resume from, starts fresh exactly as ``resume=False`` would. A run that had
            already stopped early resumes to a no-op rather than training past its stop.
        run_config: The run's fully resolved configuration (model, encoder, data,
            training), saved in ``last.pt`` and compared on resume. ``config`` alone
            covers only the loop's own settings, so without this a resume would accept a
            changed architecture, cohort or loss weight and report both halves as one run.

    Returns:
        Path to the checkpoint with the best validation metric.

    Raises:
        ValueError: If ``early_stopping_metric`` depends on a decision threshold, or
            ``resume`` is set and the checkpoint's config or commit does not match.
    """
    if config.early_stopping_metric not in THRESHOLD_FREE_METRICS:
        raise ValueError(
            f"early_stopping_metric {config.early_stopping_metric!r} depends on a "
            f"decision threshold, and none exists until training is over — it is chosen "
            f"on validation subjects afterwards. Watch one of "
            f"{sorted(THRESHOLD_FREE_METRICS)} instead."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    # Mixed precision is a CUDA feature. Enabling it on CPU would silently do nothing
    # while the run record claimed otherwise.
    use_amp = config.mixed_precision and device.type == "cuda"
    scaler = _grad_scaler(use_amp)
    accumulate = max(1, config.accumulate_grad_batches)

    best_value = -math.inf
    best_path = output_dir / BEST_CHECKPOINT_FILENAME
    last_path = output_dir / ARTIFACTS_DIRNAME / LAST_CHECKPOINT_FILENAME
    since_improvement = 0
    history: list[dict[str, float]] = []
    start_epoch = 0
    anatomy_scaler: AnatomyTargetScaler | None = None

    checkpoint = _load_last_checkpoint(last_path, device) if resume else None
    if checkpoint is not None:
        _check_resume_compatible(checkpoint, config, run_config)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_value = float(checkpoint["best_value"])
        since_improvement = int(checkpoint["since_improvement"])
        anatomy_scaler = _scaler_from_state(checkpoint.get("anatomy_scaler"))
        _restore_rng_state(checkpoint["rng_state"])
        # Rows past the checkpoint come from an epoch whose last.pt was never written
        # (a crash between the history write and the checkpoint write). That epoch runs
        # again, so its stale row is dropped rather than recorded twice.
        history = [
            row
            for row in _read_history(output_dir / HISTORY_FILENAME)
            if row["epoch"] < start_epoch
        ]
        _record_dirty_resume(output_dir / PROVENANCE_FILENAME)
        if since_improvement >= config.early_stopping_patience:
            # The run had already stopped early; continuing would train epochs the
            # uninterrupted run never trained, and could overwrite best.pt.
            start_epoch = config.max_epochs
    else:
        # Before anything can fail. This is the whole reason provenance is captured at
        # the start of a run rather than written out with the results.
        if provenance is not None:
            provenance.write(output_dir / PROVENANCE_FILENAME)
        anatomy_scaler = _fit_anatomy_scaler(train_loader) if standardize_anatomy else None

    for epoch in range(start_epoch, config.max_epochs):
        # Augmentation must differ between epochs or it degenerates into fixed
        # preprocessing; the dataset owns that draw.
        set_epoch = getattr(getattr(train_loader, "dataset", None), "set_epoch", None)
        if callable(set_epoch):
            set_epoch(epoch)

        model.train()
        running = {"total": 0.0, "classification": 0.0, "anatomy": 0.0}
        seen = 0
        optimizer.zero_grad(set_to_none=True)

        for index, raw in enumerate(train_loader):
            batch = raw.to(device)
            targets = batch.anatomy_targets
            if targets is not None and anatomy_scaler is not None:
                targets = anatomy_scaler.transform(targets)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(batch)
                losses = objective(
                    outputs["logits"],
                    batch.labels,
                    outputs.get("anatomy"),
                    targets,
                    anatomy_mask=batch.anatomy_mask,
                )
            # Divided before backward, so the accumulated gradient is the *mean* over
            # the effective batch rather than its sum. Without this the effective
            # learning rate scales with accumulate_grad_batches.
            scaler.scale(losses["total"] / accumulate).backward()

            if (index + 1) % accumulate == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            for key in running:
                running[key] += float(losses[key].detach())
            seen += 1

        # A final partial group would otherwise be computed and thrown away, so the
        # last few sequences of every epoch would never reach the weights.
        if seen % accumulate:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if seen == 0:
            raise ValueError(
                "the training loader yielded no batches. With drop_last=True a "
                "partition smaller than one batch vanishes entirely, and the run would "
                "otherwise proceed through every epoch updating nothing."
            )

        labels, scores, _ = evaluate_split(model, val_loader, device)
        # 0.5 is a placeholder the watched metric never reads: only threshold-free
        # metrics are allowed here (checked on entry), and ROC-AUC ignores it.
        metrics = compute_metrics(labels, scores, threshold=0.5)
        watched = float(getattr(metrics, config.early_stopping_metric))

        divisor = max(seen, 1)
        record = {
            "epoch": float(epoch),
            "train_loss": running["total"] / divisor,
            "train_classification": running["classification"] / divisor,
            "train_anatomy": running["anatomy"] / divisor,
            "val_loss": _validation_loss(labels, scores),
            "val_roc_auc": metrics.roc_auc,
            f"val_{config.early_stopping_metric}": watched,
        }
        history.append(record)
        _write_history(output_dir / HISTORY_FILENAME, history)

        # NaN counts as no improvement, never as a best. A single-class validation
        # split leaves ROC-AUC undefined, and treating that as a win would checkpoint a
        # model nothing was measured on.
        if math.isfinite(watched) and watched > best_value + 1e-6:
            best_value = watched
            since_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    config.early_stopping_metric: watched,
                    "config": vars(config),
                    # Kept with the weights so a prediction can be reported back in
                    # mm^3, and so the statistics the run used are recoverable.
                    "anatomy_scaler": _scaler_state(anatomy_scaler),
                },
                best_path,
            )
        else:
            since_improvement += 1

        # After the best.pt decision, so last.pt's since_improvement/best_value are
        # this epoch's final values — including on the epoch that triggers the break
        # below, which is exactly the epoch a real interruption would land on.
        _save_last_checkpoint(
            last_path,
            model_state=model.state_dict(),
            optimizer_state=optimizer.state_dict(),
            scaler_state=scaler.state_dict(),
            epoch=epoch,
            best_value=best_value,
            since_improvement=since_improvement,
            anatomy_scaler=_scaler_state(anatomy_scaler),
            config=vars(config),
            run_config=None if run_config is None else dict(run_config),
            git_commit=git_commit(),
            rng_state=_rng_state(),
        )

        if since_improvement >= config.early_stopping_patience:
            break

    if not best_path.exists():
        # Every epoch was unmeasurable. The run still has to leave a checkpoint, or the
        # failure surfaces much later as a missing file.
        torch.save(
            {"model_state": model.state_dict(), "epoch": -1, "config": vars(config)},
            best_path,
        )
    return best_path


def _fit_anatomy_scaler(train_loader: DataLoader[object]) -> AnatomyTargetScaler:
    """Fit the anatomy scaler from the training loader's own sequences.

    Reads the sequence records, not the scans, so it costs a pass over a list rather
    than over the data.

    Raises:
        ValueError: If the training dataset does not expose its sequences. Fitting from
            anything else would reopen the question this function exists to close.
    """
    sequences = getattr(getattr(train_loader, "dataset", None), "sequences", None)
    if sequences is None:
        raise ValueError(
            "standardize_anatomy needs a training dataset that exposes `.sequences`, so "
            "the scaler is fitted from the training partition and nothing else."
        )
    return AnatomyTargetScaler.fit_from_sequences(sequences)


def _scaler_state(scaler: AnatomyTargetScaler | None) -> dict[str, list[float]] | None:
    """The fitted constants as plain lists, so a checkpoint round-trips through JSON."""
    if scaler is None or scaler.mean is None or scaler.scale is None:
        return None
    return {"mean": scaler.mean.tolist(), "scale": scaler.scale.tolist()}


def _scaler_from_state(state: dict[str, list[float]] | None) -> AnatomyTargetScaler | None:
    """The inverse of :func:`_scaler_state`, for resuming without refitting.

    Restored rather than refitted from ``train_loader`` again: the fit is deterministic
    given the same training records, so refitting would agree — but trusting the
    checkpoint is the one path that cannot drift if a future change makes it not.
    """
    if state is None:
        return None
    scaler = AnatomyTargetScaler()
    scaler.mean = torch.tensor(state["mean"], dtype=torch.float32)
    scaler.scale = torch.tensor(state["scale"], dtype=torch.float32)
    return scaler


def _rng_state() -> dict[str, Any]:
    """Every generator a training step can draw from, so a resumed run draws the same
    augmentation and dropout sequence an uninterrupted one would have."""
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    # Both generators require a CPU ByteTensor regardless of where the checkpoint was
    # loaded — `_load_last_checkpoint`'s `map_location` moves every tensor in the file
    # to the training device, RNG state included, and `set_rng_state` rejects anything
    # else.
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    cuda_state = state.get("torch_cuda")
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([tensor.cpu() for tensor in cuda_state])


def _save_last_checkpoint(path: Path, **payload: Any) -> None:
    """Write the resume checkpoint atomically.

    A crash mid-write must never leave a truncated ``last.pt`` that a later resume
    loads as though it were complete. Writing to a sibling temp file and renaming it
    into place is atomic on both POSIX and Windows (``os.replace``), so ``path`` is
    always either the previous complete checkpoint or the new one, never a partial one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def _load_last_checkpoint(path: Path, device: torch.device) -> dict[str, Any] | None:
    """The resume checkpoint, or None when there is nothing to resume from.

    ``weights_only=False``: unlike a pretrained checkpoint from outside the project
    (:mod:`oasis_dl.models.encoder`), this file was written by this same loop in the
    same run directory it is now being read from, and it carries the NumPy RNG state
    tuple that ``weights_only=True``'s restricted unpickler refuses.
    """
    if not path.exists():
        return None
    return torch.load(path, map_location=device, weights_only=False)


def _check_resume_compatible(
    checkpoint: dict[str, Any],
    config: TrainingConfig,
    run_config: Mapping[str, Any] | None,
) -> None:
    """Refuse a resume whose config or commit differs from the checkpoint's.

    Continuing under a different budget or hyperparameters would train the epochs
    before and after the resume point under two different experiments and report them
    as one run. Continuing at a different commit has the same problem ADR-0008 names
    for a dirty checkout: the code that produced half the run would not exist anywhere.
    """
    saved_config = checkpoint.get("config", {})
    current_config = vars(config)
    if saved_config != current_config:
        differing = sorted(
            key
            for key in set(saved_config) | set(current_config)
            if saved_config.get(key) != current_config.get(key)
        )
        raise ValueError(
            f"cannot resume: the config changed in {differing}. A resumed run must use "
            f"the exact config its checkpoint was written under, or the epochs before "
            f"and after the resume point were not trained under one budget."
        )

    saved_run = checkpoint.get("run_config")
    current_run = None if run_config is None else dict(run_config)
    if saved_run != current_run:
        differing = sorted(
            key
            for key in set(_flatten(saved_run)) | set(_flatten(current_run))
            if _flatten(saved_run).get(key) != _flatten(current_run).get(key)
        )
        raise ValueError(
            f"cannot resume: the config changed in {differing or ['run_config']}. The "
            f"model, data and loss must be exactly those the checkpoint was trained under."
        )

    saved_commit = checkpoint.get("git_commit")
    current_commit = git_commit()
    # "unknown" means git could not be read at the time; neither side can be trusted,
    # so the check is skipped rather than refusing a resume no one could fix.
    if (
        saved_commit not in (None, "unknown")
        and current_commit != "unknown"
        and saved_commit != current_commit
    ):
        raise ValueError(
            f"cannot resume: the checkpoint was written at commit {saved_commit[:7]} "
            f"but the checkout is now at {current_commit[:7]}. Resuming across a code "
            f"change means the run's two halves do not share a commit to reproduce "
            f"from (ADR-0008)."
        )


def _flatten(config: Mapping[str, Any] | None, prefix: str = "") -> dict[str, Any]:
    """Nested config as dotted keys, so a refusal can name exactly what changed."""
    flat: dict[str, Any] = {}
    for key, value in (config or {}).items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(_flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def _record_dirty_resume(provenance_path: Path) -> None:
    """Mark the run dirty when it resumes on a checkout with uncommitted changes.

    The commit check cannot see uncommitted edits, so a run started clean and resumed
    dirty would otherwise be reported as reproducible from its commit (ADR-0008).
    """
    if not git_is_dirty():
        return
    warnings.warn(
        "resuming on a dirty checkout: the run's provenance is now marked dirty, which "
        "disqualifies it from a reported number (ADR-0008).",
        stacklevel=3,
    )
    if not provenance_path.exists():
        return
    record = json.loads(provenance_path.read_text())
    if not record.get("git_dirty", False):
        record["git_dirty"] = True
        provenance_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def _validation_loss(labels: list[int], scores: list[float]) -> float:
    """Unweighted BCE on the validation partition, for the history only.

    Logged rather than watched. Early stopping reads ROC-AUC because that is what the
    report compares on, and the two genuinely diverge — a model can grow confident
    about nothing, lowering loss while its ranking stays at chance.
    """
    probabilities = torch.tensor(scores, dtype=torch.float32).clamp(1e-7, 1 - 1e-7)
    return float(
        functional.binary_cross_entropy(probabilities, torch.tensor(labels, dtype=torch.float32))
    )


def _write_history(path: Path, history: list[dict[str, float]]) -> None:
    """Rewrite the history after every epoch, so a crashed run still leaves one."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def _read_history(path: Path) -> list[dict[str, float]]:
    """The inverse of :func:`_write_history`, so a resumed run appends rather than
    overwrites the epochs an earlier process already recorded."""
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(handle)]


def evaluate_split(
    model: nn.Module,
    loader: DataLoader[object],
    device: torch.device | None = None,
) -> tuple[list[int], list[float], list[str]]:
    """Run inference over a partition.

    Returns labels, scores, and subject ids — the three things
    :mod:`oasis_dl.evaluation.metrics` and :mod:`oasis_dl.evaluation.bootstrap` need.
    Returning raw predictions rather than metrics keeps scoring in one place and keeps
    this function usable for validation and test alike.

    Leaves the model in eval mode. Returns **probabilities**, not logits: a fixed
    threshold has to mean the same thing for every arm.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    labels: list[int] = []
    scores: list[float] = []
    subjects: list[str] = []
    with torch.no_grad():
        for raw in loader:
            batch = raw.to(device)
            outputs = model(batch)
            scores.extend(torch.sigmoid(outputs["logits"].float()).cpu().tolist())
            labels.extend(int(value) for value in batch.labels.cpu().tolist())
            subjects.extend(str(subject) for subject in batch.subject_ids)
    return labels, scores, subjects
