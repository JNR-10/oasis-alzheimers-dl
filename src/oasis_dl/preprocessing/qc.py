"""Visual QC montages for preprocessed volumes (#15).

A human must look at a random sample and every failure. Montages are mid-slice
orthographic views written under ``OASIS_ROOT`` (gitignored).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from oasis_dl.preprocessing.pipeline import load_nifti


def write_orthographic_montage(
    volume_path: Path,
    output_path: Path,
    *,
    title: str = "",
) -> Path:
    """Write a PNG with axial / coronal / sagittal mid-slices of a 96³ (or any) volume."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img = load_nifti(volume_path)
    data = np.asanyarray(img.dataobj, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError(f"expected 3D volume, got shape {data.shape}")

    # Volumes are LAS after stage orient. Mid-slices: axial (S), coronal (A), sagittal (L).
    mid = tuple(s // 2 for s in data.shape)
    slices = (
        ("axial (LAS z)", np.asarray(data[:, :, mid[2]]).T),
        ("coronal (LAS y)", np.asarray(data[:, mid[1], :]).T),
        ("sagittal (LAS x)", np.asarray(data[mid[0], :, :]).T),
    )

    finite = data[np.isfinite(data)]
    vmin = float(np.percentile(finite, 1)) if finite.size else 0.0
    vmax = float(np.percentile(finite, 99)) if finite.size else 1.0

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    for ax, (name, plane) in zip(axes, slices, strict=True):
        ax.imshow(plane, cmap="gray", vmin=vmin, vmax=vmax, origin="lower", aspect="equal")
        ax.set_title(name)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


def select_qc_sessions(
    session_ids: list[str],
    *,
    failures: list[str],
    sample_size: int = 20,
    seed: int = 20261128,
) -> list[str]:
    """Every failure plus a random sample of successes (no subject IDs beyond session ids)."""
    rng = np.random.default_rng(seed)
    chosen = set(failures)
    remaining = [s for s in session_ids if s not in chosen]
    if remaining and sample_size > 0:
        take = min(sample_size, len(remaining))
        chosen.update(rng.choice(remaining, size=take, replace=False).tolist())
    return sorted(chosen)
