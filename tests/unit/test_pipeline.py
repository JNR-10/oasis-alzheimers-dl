"""Unit tests for the MRI preprocessing pipeline (#15)."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from oasis_dl.preprocessing.pipeline import (
    PreprocessingConfig,
    Stage,
    SubjectReference,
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


def _head(shape: tuple[int, int, int] = (48, 48, 48)) -> np.ndarray:
    """A smooth ellipsoid with an off-centre bright block, so rotation is visible."""
    z, y, x = np.indices(shape, dtype=np.float32)
    cz, cy, cx = (s // 2 for s in shape)
    inside = ((x - cx) / 14) ** 2 + ((y - cy) / 18) ** 2 + ((z - cz) / 12) ** 2 <= 1
    data = 100.0 * inside
    data[cz - 2 : cz + 6, cy + 4 : cy + 12, cx - 8 : cx - 2] = 220.0
    return gaussian_filter(data, 1.5).astype(np.float32)


def _rotate_z(degrees: float) -> np.ndarray:
    a = np.deg2rad(degrees)
    m = np.eye(4)
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return m


def _shift(dx: float, dy: float, dz: float) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = (dx, dy, dz)
    return m


def _correlation(a: Path, b: Path) -> float:
    u = nib.load(a).get_fdata().ravel()
    v = nib.load(b).get_fdata().ravel()
    return float(np.corrcoef(u, v)[0, 1])


class TestWithinSubjectRegistration:
    def test_later_visit_lands_where_the_reference_visit_does(self, tmp_path: Path) -> None:
        # One head, scanned twice in different positions. The second visit is rotated
        # and shifted relative to the first, which is itself off the template. Carried
        # through the reference's template transform, the second visit must land on
        # the first. With the two transforms composed in the wrong order this
        # correlation falls to about 0.95.
        data = _head()
        centre = _shift(-24, -24, -24)
        nib.save(nib.Nifti1Image(data, centre), tmp_path / "template.nii.gz")
        first = _shift(4, -3, 2) @ _rotate_z(8) @ centre
        second = _shift(-3, 5, 1) @ _rotate_z(-10) @ first
        nib.save(nib.Nifti1Image(data, first), tmp_path / "first.nii.gz")
        nib.save(nib.Nifti1Image(data, second), tmp_path / "second.nii.gz")
        cfg = PreprocessingConfig(
            volume_shape=(32, 32, 32),
            template_path=tmp_path / "template.nii.gz",
            allow_dev_skull_strip=True,
        )
        reference = SubjectReference.in_directory(tmp_path / "reference")

        first_results = preprocess_session(
            tmp_path / "first.nii.gz",
            tmp_path / "first_out.nii.gz",
            cfg,
            save_reference_to=reference,
        )
        second_results = preprocess_session(
            tmp_path / "second.nii.gz",
            tmp_path / "second_out.nii.gz",
            cfg,
            within_subject_reference=reference,
        )

        assert first_results[-1].succeeded
        assert second_results[-1].succeeded
        assert reference.exists()
        register = next(r for r in second_results if r.stage is Stage.REGISTER)
        assert "subject reference" in register.message
        assert _correlation(tmp_path / "first_out.nii.gz", tmp_path / "second_out.nii.gz") > 0.99

    def test_missing_reference_fails_the_register_stage(self, tmp_path: Path) -> None:
        raw = _synthetic_brain(tmp_path / "raw.nii.gz")
        cfg = PreprocessingConfig(
            volume_shape=(32, 32, 32),
            template_path=_template(tmp_path / "template.nii.gz"),
            allow_dev_skull_strip=True,
        )
        results = preprocess_session(
            raw,
            tmp_path / "out.nii.gz",
            cfg,
            within_subject_reference=SubjectReference.in_directory(tmp_path / "absent"),
        )
        assert results[-1].stage is Stage.REGISTER
        assert not results[-1].succeeded
        assert not (tmp_path / "out.nii.gz").exists()

    @pytest.mark.parametrize(
        ("target", "use", "save"),
        [
            ("within_subject_then_template", True, True),
            ("template", True, False),
            ("template", False, True),
            ("affine_to_mni", False, False),
        ],
    )
    def test_rejects_inconsistent_reference_arguments(
        self, tmp_path: Path, target: str, use: bool, save: bool
    ) -> None:
        reference = SubjectReference.in_directory(tmp_path / "reference")
        cfg = PreprocessingConfig(registration_target=target, allow_dev_skull_strip=True)
        with pytest.raises(ValueError):
            preprocess_session(
                tmp_path / "raw.nii.gz",
                tmp_path / "out.nii.gz",
                cfg,
                within_subject_reference=reference if use else None,
                save_reference_to=reference if save else None,
            )
