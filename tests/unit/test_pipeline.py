"""Unit tests for the MRI preprocessing pipeline (#15)."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from oasis_dl.preprocessing.pipeline import (
    PreprocessingConfig,
    Stage,
    effective_voxel_size_mm,
    preprocess_session,
)


def _synthetic_brain(path: Path, shape: tuple[int, int, int] = (48, 56, 44)) -> Path:
    rng = np.random.default_rng(0)
    data = np.zeros(shape, dtype=np.float32)
    data[12:36, 14:42, 10:34] = 200.0 + rng.normal(0, 5, size=data[12:36, 14:42, 10:34].shape)
    aff = np.eye(4)
    nib.save(nib.Nifti1Image(data, aff), path)
    return path


def _template(path: Path) -> Path:
    data = np.zeros((170, 206, 162), dtype=np.float32)
    data[50:120, 60:150, 40:130] = 150.0
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)
    return path


class TestPreprocessSession:
    def test_full_pipeline_on_synthetic_volume(self, tmp_path: Path) -> None:
        raw = _synthetic_brain(tmp_path / "raw.nii.gz")
        template = _template(tmp_path / "template.nii.gz")
        out = tmp_path / "out.nii.gz"
        cfg = PreprocessingConfig(
            volume_shape=(32, 32, 32),
            template_path=template,
            allow_dev_skull_strip=True,
        )
        results = preprocess_session(raw, out, cfg)
        assert results[-1].succeeded
        assert out.is_file()
        assert nib.load(out).shape == (32, 32, 32)

    def test_stops_at_first_failure(self, tmp_path: Path) -> None:
        cfg = PreprocessingConfig(
            template_path=tmp_path / "missing_template.nii.gz",
            allow_dev_skull_strip=True,
        )
        results = preprocess_session(tmp_path / "absent.nii.gz", tmp_path / "out.nii.gz", cfg)
        assert results
        assert not results[0].succeeded
        assert results[0].stage is Stage.ORIENT

    def test_measures_anisotropic_voxel_size_from_template(self, tmp_path: Path) -> None:
        template = _template(tmp_path / "template.nii.gz")
        zooms = effective_voxel_size_mm(template, (96, 96, 96))
        assert zooms[0] == pytest.approx(170 / 96, rel=1e-4)
        assert zooms[1] == pytest.approx(206 / 96, rel=1e-4)
        assert zooms[2] == pytest.approx(162 / 96, rel=1e-4)
