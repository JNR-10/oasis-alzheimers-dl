"""Arm **B2** — 3DSC-TF (Qiang et al., *Expert Systems with Applications*, 2025).

A recent 3D convolution-Transformer comparison, single-scan by design. Reinstated as a
post-hoc addition by the protocol amendment of 2026-12-12 and compared with B1 only.

Reimplemented here from the architecture described in the paper and read from its
public repository (github.com/NWPU-903PR/3DSC-TF). That repository has no licence, so
none of its code is copied. Every way this differs from the published model is listed in
the report; the ones that live in this file are:

- **Patch geometry.** These volumes are 96³ at about 2 mm, so patches are 16³ voxels at
  stride 8 instead of the paper's 32³ at stride 16 on a ~1 mm crop: roughly the same
  physical size. The candidate grid covers the whole preprocessed volume, which is
  already registered and cropped, rather than a fixed MNI crop.
- **One logit.** The paper's head is a two-class softmax; every arm here emits one logit
  for the shared binary objective.
- **Packed branches.** The paper gives each selected patch its own CNN, with no weight
  sharing between patches. Here the ``n_patches`` CNNs are packed into grouped
  convolutions (``groups=n_patches``), which is the same set of independent networks
  computed in one call instead of a Python loop over patches.

What is *not* changed: each patch keeps its own unshared CNN (two convolution stages, a
depthwise-separable residual block, global pooling), followed by a class-token
Transformer, and the patches are chosen by a per-position two-sample t-test on patch
intensity sums between impaired and cognitively normal scans.

**Patch selection uses labels.** It is fitted once, on training-partition target visits
only (ADR-0001), by :func:`fit_patch_selection`, and stored in the model as a buffer so
that ``best.pt`` carries it and evaluation never refits it.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from scipy.stats import ttest_ind
from torch import nn

from oasis_dl.data.dataset import SequenceBatch, load_scan
from oasis_dl.types import VisitSequence

__all__ = [
    "ThreeDSCTF",
    "fit_patch_selection",
    "patch_grid_shape",
    "patch_sums",
    "select_patches",
]


def patch_grid_shape(
    volume_shape: tuple[int, int, int], patch_size: int, stride: int
) -> tuple[int, int, int]:
    """Number of candidate patch positions along each axis.

    Raises:
        ValueError: If the patches do not tile the volume exactly at this stride, which
            would leave a margin no candidate covers.
    """
    grid = []
    for side in volume_shape:
        if side < patch_size or (side - patch_size) % stride:
            raise ValueError(
                f"{patch_size}^3 patches at stride {stride} do not tile a side of {side} "
                f"voxels exactly"
            )
        grid.append((side - patch_size) // stride + 1)
    return (grid[0], grid[1], grid[2])


def patch_sums(scan: torch.Tensor, patch_size: int, stride: int) -> np.ndarray:
    """Intensity sum of every candidate patch of one ``(1, D, H, W)`` scan.

    Returns:
        ``(gd, gh, gw)`` float64 array, one sum per candidate position.
    """
    if scan.dim() != 4 or scan.shape[0] != 1:
        raise ValueError(f"expected a (1, D, H, W) scan, got {tuple(scan.shape)}")
    pooled = F.avg_pool3d(scan.double().unsqueeze(0), kernel_size=patch_size, stride=stride)
    return (pooled[0, 0] * patch_size**3).numpy()


def select_patches(
    sums: np.ndarray, labels: Sequence[int], n_patches: int, stride: int
) -> torch.Tensor:
    """The ``n_patches`` positions whose sums differ most between the two classes.

    A two-sample t-test (equal variances, as published) per position between label 1
    and label 0. Positions are ranked by p-value, ascending; a position whose test is
    undefined (constant sums) ranks last. Ties keep grid order, so the ranking is a
    deterministic function of its inputs.

    Args:
        sums: ``(n_scans, gd, gh, gw)`` patch sums, one row per training scan.
        labels: One 0/1 label per row of ``sums``.
        n_patches: How many positions to keep.
        stride: Grid spacing in voxels, to turn grid indices into voxel origins.

    Returns:
        ``(n_patches, 3)`` int64 voxel origins, most discriminative first. The order is
        the token order the Transformer sees.

    Raises:
        ValueError: If a class is missing, or there are fewer candidates than requested.
    """
    y = np.asarray(labels)
    if sums.ndim != 4 or sums.shape[0] != y.shape[0]:
        raise ValueError(f"expected {y.shape[0]} rows of 3-D sums, got {sums.shape}")
    if not ((y == 1).any() and (y == 0).any()):
        raise ValueError("patch selection needs both classes in the scans it is fitted on")
    grid = sums.shape[1:]
    if n_patches > int(np.prod(grid)):
        raise ValueError(f"{n_patches} patches requested from a {grid} grid")

    flat = sums.reshape(sums.shape[0], -1)
    # Background patches can be the same value in every scan (skull-stripped, z-scored
    # volumes); their test is undefined and they rank last below, so the warning scipy
    # raises for them is expected rather than a fault.
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p_values = ttest_ind(flat[y == 1], flat[y == 0], axis=0).pvalue
    p_values = np.where(np.isnan(p_values), np.inf, p_values)
    chosen = np.argsort(p_values, kind="stable")[:n_patches]
    indices = np.stack(np.unravel_index(chosen, grid), axis=1)
    return torch.as_tensor(indices * stride, dtype=torch.int64)


def fit_patch_selection(
    sequences: Iterable[VisitSequence],
    *,
    patch_size: int,
    stride: int,
    n_patches: int,
    load: Callable[[Path], torch.Tensor] = load_scan,
) -> torch.Tensor:
    """Fit B2's patch selection on the target visits of ``sequences``.

    Pass the **training partition only**. This reads each sequence's target-visit scan
    and label and nothing else, so validation and test subjects cannot inform the choice
    unless the caller hands them in.

    Returns:
        ``(n_patches, 3)`` voxel origins, as :func:`select_patches`.
    """
    sums, labels = [], []
    for sequence in sequences:
        sums.append(patch_sums(load(sequence.target_visit.scan_path), patch_size, stride))
        labels.append(int(sequence.label))
    if not sums:
        raise ValueError("patch selection needs at least one training sequence")
    return select_patches(np.stack(sums), labels, n_patches, stride)


def _conv_bn_relu(in_ch: int, out_ch: int, kernel: int, groups: int) -> list[nn.Module]:
    return [
        nn.Conv3d(in_ch, out_ch, kernel_size=kernel, padding=kernel // 2, groups=groups),
        nn.BatchNorm3d(out_ch),
        nn.ReLU(inplace=True),
    ]


class _PatchCNNs(nn.Module):
    """``n`` independent per-patch CNNs, packed as grouped convolutions.

    Channel block ``i`` belongs to patch ``i`` throughout, and every convolution and
    batch norm acts within blocks only, so no weight or statistic is shared between
    patches. Per patch: 3³ and 1³ convolutions widening 1 → 16 → 32, max-pool, then
    32 → 64 → ``width``, max-pool; a residual block of two depthwise-separable
    convolutions; global average pooling.
    """

    def __init__(self, n: int, width: int) -> None:
        super().__init__()
        self.n, self.width = n, width
        layers: list[nn.Module] = []
        for c_in, c_out in ((1, 16), (16, 32)):
            layers += _conv_bn_relu(n * c_in, n * c_out, 3, n)
            layers += _conv_bn_relu(n * c_out, n * c_out, 1, n)
        layers.append(nn.MaxPool3d(2))
        for c_in, c_out in ((32, 64), (64, width)):
            layers += _conv_bn_relu(n * c_in, n * c_out, 3, n)
            layers += _conv_bn_relu(n * c_out, n * c_out, 1, n)
        layers.append(nn.MaxPool3d(2))
        self.stem = nn.Sequential(*layers)

        separable: list[nn.Module] = []
        for _ in range(2):
            separable += [
                nn.Conv3d(n * width, n * width, kernel_size=3, padding=1, groups=n * width),
                nn.Conv3d(n * width, n * width, kernel_size=1, groups=n),
                nn.BatchNorm3d(n * width),
                nn.ReLU(inplace=True),
            ]
        self.residual = nn.Sequential(*separable)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """``(batch, n, p, p, p)`` -> ``(batch, n, width)``."""
        x = self.stem(patches)
        x = x + self.residual(x)
        return x.mean(dim=(2, 3, 4)).view(patches.shape[0], self.n, self.width)


class ThreeDSCTF(nn.Module):
    """**B2** — selected 3D patches, one CNN each, then a class-token Transformer.

    Untrained and unfitted at construction: :meth:`set_patch_origins` must be called
    with the training-partition selection before the first forward pass, and loading a
    checkpoint restores it.
    """

    patch_origins: torch.Tensor
    """``(n_patches, 3)`` voxel origins; a buffer, so checkpoints carry it."""

    def __init__(
        self,
        *,
        volume_shape: tuple[int, int, int],
        patch_size: int,
        patch_stride: int,
        n_patches: int,
        embedding_dim: int,
        n_transformer_layers: int,
        n_heads: int,
        mlp_ratio: float,
    ) -> None:
        super().__init__()
        self.volume_shape = volume_shape
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.n_patches = n_patches
        self.grid_shape = patch_grid_shape(volume_shape, patch_size, patch_stride)

        # -1 marks "not fitted"; a forward pass refuses it.
        self.register_buffer("patch_origins", torch.full((n_patches, 3), -1, dtype=torch.int64))

        self.patch_cnns = _PatchCNNs(n_patches, embedding_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, embedding_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=n_heads,
            dim_feedforward=int(embedding_dim * mlp_ratio),
            dropout=0.0,
            activation="gelu",
            layer_norm_eps=1e-6,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=n_transformer_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(embedding_dim, eps=1e-6)
        self.head = nn.Linear(embedding_dim, 1)
        self._init_transformer_weights()

    def _init_transformer_weights(self) -> None:
        # As published: truncated-normal tokens (std 0.02) and linear weights (std 0.01),
        # zero biases, unit LayerNorm. Convolutions keep PyTorch's default init.
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for module in [*self.transformer.modules(), self.norm, self.head]:
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.01)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.MultiheadAttention):
                # The fused q/k/v projection is a bare parameter, not an nn.Linear.
                nn.init.trunc_normal_(module.in_proj_weight, std=0.01)
                nn.init.zeros_(module.in_proj_bias)

    @property
    def is_fitted(self) -> bool:
        return bool((self.patch_origins >= 0).all())

    def set_patch_origins(self, origins: torch.Tensor) -> None:
        """Install the fitted selection: ``(n_patches, 3)`` voxel origins on the grid."""
        origins = torch.as_tensor(origins, dtype=torch.int64)
        if tuple(origins.shape) != (self.n_patches, 3):
            raise ValueError(f"expected ({self.n_patches}, 3) origins, got {tuple(origins.shape)}")
        if (origins % self.patch_stride).any():
            raise ValueError(f"origins must lie on the stride-{self.patch_stride} grid")
        limit = torch.tensor(self.grid_shape) * self.patch_stride
        if (origins < 0).any() or (origins >= limit).any():
            raise ValueError("origins fall outside the volume's candidate grid")
        if len({tuple(row) for row in origins.tolist()}) != self.n_patches:
            raise ValueError("origins repeat a patch")
        self.patch_origins.copy_(origins.to(self.patch_origins.device))

    def extract_patches(self, volumes: torch.Tensor) -> torch.Tensor:
        """``(batch, 1, D, H, W)`` -> ``(batch, n_patches, p, p, p)``, in selection order."""
        p, s = self.patch_size, self.patch_stride
        windows = volumes[:, 0].unfold(1, p, s).unfold(2, p, s).unfold(3, p, s)
        grid = self.patch_origins // s
        return windows[:, grid[:, 0], grid[:, 1], grid[:, 2]]

    def forward(self, batch: SequenceBatch) -> dict[str, torch.Tensor]:
        """Returns ``{"logits": (batch,)}`` from the target visit, ``scans[:, -1]``."""
        scans = batch.scans
        if scans.dim() != 6:
            raise ValueError(
                f"expected (batch, visits, 1, D, H, W) scans, got {tuple(scans.shape)}"
            )
        if tuple(scans.shape[-3:]) != self.volume_shape:
            raise ValueError(f"expected {self.volume_shape} volumes, got {tuple(scans.shape[-3:])}")
        if not self.is_fitted:
            raise RuntimeError(
                "B2's patch selection is not fitted: call set_patch_origins with the "
                "training-partition selection, or load a checkpoint that carries it"
            )
        tokens = self.patch_cnns(self.extract_patches(scans[:, -1]))
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        x = torch.cat([cls, tokens], dim=1) + self.pos_embed
        x = self.norm(self.transformer(x))
        return {"logits": self.head(x[:, 0]).squeeze(-1)}
