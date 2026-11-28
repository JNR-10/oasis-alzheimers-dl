"""Unit tests for preprocessing QC montages (#15)."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from oasis_dl.preprocessing.qc import select_qc_sessions, write_orthographic_montage


def test_select_qc_includes_all_failures() -> None:
    chosen = select_qc_sessions(
        ["a", "b", "c", "d", "e"],
        failures=["c", "e"],
        sample_size=2,
        seed=0,
    )
    assert "c" in chosen and "e" in chosen
    assert len(chosen) == 4  # 2 failures + 2 sampled successes


def test_write_orthographic_montage(tmp_path: Path) -> None:
    data = np.zeros((32, 32, 32), dtype=np.float32)
    data[8:24, 8:24, 8:24] = 1.0
    vol = tmp_path / "vol.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), vol)
    out = write_orthographic_montage(vol, tmp_path / "montage.png", title="test")
    assert out.is_file() and out.stat().st_size > 0
