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


def _synthetic_brain(path: Path, shape: tuple[int, int, int] = (64, 64, 64)) -> Path:
    """Full-head-like volume: bright brain blob plus a faint extracranial shell.

    Registration now runs before skull-stripping (BrainIAC order), so the synthetic
    input must survive rigid alignment to the template and still leave non-zero brain
    voxels after the Otsu strip.
    """
    rng = np.random.default_rng(0)
    data = np.zeros(shape, dtype=np.float32)
    # faint "skull" shell so N4/otsu have something outside the brain
    data[2:-2, 2:-2, 2:-2] = 30.0
    data[16:48, 16:48, 16:48] = 200.0 + rng.normal(0, 5, size=(32, 32, 32))
    aff = np.eye(4)
    nib.save(nib.Nifti1Image(data, aff), path)
    return path


def _template(path: Path) -> Path:
    # Same grid size as the synthetic head so rigid registration stays well-posed in tests.
    data = np.zeros((64, 64, 64), dtype=np.float32)
    data[2:-2, 2:-2, 2:-2] = 25.0
    data[16:48, 16:48, 16:48] = 150.0
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)
    return path


class TestHdBetInvocation:
    def test_passes_nii_gz_output_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from oasis_dl.preprocessing import pipeline as pipeline_mod

        raw = _synthetic_brain(tmp_path / "raw.nii.gz")
        out = tmp_path / "brain.nii.gz"
        seen: list[list[str]] = []

        def fake_run(cmd: list[str], **_kwargs: object):  # type: ignore[no-untyped-def]
            seen.append(cmd)
            # HD-BET 2.x writes the stripped volume to -o.
            dest = Path(cmd[cmd.index("-o") + 1])
            assert str(dest).endswith(".nii.gz")
            shutil_copy = __import__("shutil").copyfile
            shutil_copy(raw, dest)

            class Proc:
                returncode = 0
                stdout = ""
                stderr = ""

            return Proc()

        monkeypatch.setattr(pipeline_mod.subprocess, "run", fake_run)
        result = pipeline_mod._run_hd_bet(raw, out)
        assert result.succeeded
        assert seen and str(seen[0][seen[0].index("-o") + 1]).endswith(".nii.gz")


class TestPreprocessSession:
    def test_stage_order_registers_before_brain_extract(self, tmp_path: Path) -> None:
        raw = _synthetic_brain(tmp_path / "raw.nii.gz")
        template = _template(tmp_path / "template.nii.gz")
        cfg = PreprocessingConfig(
            volume_shape=(32, 32, 32),
            template_path=template,
            allow_dev_skull_strip=True,
            registration_iterations=20,
        )
        results = preprocess_session(raw, tmp_path / "out.nii.gz", cfg)
        stages = [r.stage for r in results if r.succeeded]
        assert stages.index(Stage.REGISTER) < stages.index(Stage.BRAIN_EXTRACT)

    def test_full_pipeline_on_synthetic_volume(self, tmp_path: Path) -> None:
        raw = _synthetic_brain(tmp_path / "raw.nii.gz")
        template = _template(tmp_path / "template.nii.gz")
        out = tmp_path / "out.nii.gz"
        cfg = PreprocessingConfig(
            volume_shape=(32, 32, 32),
            template_path=template,
            allow_dev_skull_strip=True,
            registration_iterations=20,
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
        # BrainIAC template shape, independent of the smaller synthetic head used above.
        data = np.zeros((170, 206, 162), dtype=np.float32)
        data[50:120, 60:150, 40:130] = 150.0
        path = tmp_path / "brainiac_shape.nii.gz"
        nib.save(nib.Nifti1Image(data, np.eye(4)), path)
        zooms = effective_voxel_size_mm(path, (96, 96, 96))
        assert zooms[0] == pytest.approx(170 / 96, rel=1e-4)
        assert zooms[1] == pytest.approx(206 / 96, rel=1e-4)
        assert zooms[2] == pytest.approx(162 / 96, rel=1e-4)


def _head(shape: tuple[int, int, int] = (48, 48, 48)) -> np.ndarray:
    """A smooth ellipsoid with an off-centre bright block, so rotation is visible.

    Includes a faint extracranial shell so register-before-strip (BrainIAC order) still
    leaves non-zero brain voxels after the Otsu fallback.
    """
    z, y, x = np.indices(shape, dtype=np.float32)
    cz, cy, cx = (s // 2 for s in shape)
    shell = ((x - cx) / 20) ** 2 + ((y - cy) / 22) ** 2 + ((z - cz) / 18) ** 2 <= 1
    inside = ((x - cx) / 14) ** 2 + ((y - cy) / 18) ** 2 + ((z - cz) / 12) ** 2 <= 1
    data = np.zeros(shape, dtype=np.float32)
    data[shell] = 40.0
    data[inside] = 180.0
    data[cz - 2 : cz + 6, cy + 4 : cy + 12, cx - 8 : cx - 2] = 220.0
    return gaussian_filter(data, 1.0).astype(np.float32)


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
            registration_iterations=40,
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
