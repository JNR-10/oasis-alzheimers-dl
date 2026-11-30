"""Unit tests for the MRI preprocessing pipeline (#15)."""

from __future__ import annotations

import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from oasis_dl.preprocessing.checkpoints import StageCheckpoints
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
    # Faint "skull" shell so N4/otsu have something outside the brain. A wide zero
    # margin keeps resampling's edge interpolation from diluting the otsu-strip
    # percentile with partial-intensity voxels (the registration fix changed the
    # fitted transform's exact sub-voxel position, which a thin margin used to expose).
    # The shell stays a clear minority of nonzero voxels (otherwise the otsu
    # percentile sits right at the shell/core boundary, where interpolation dilution
    # from any registration can tip it either way).
    data[14:-14, 14:-14, 14:-14] = 30.0
    data[16:48, 16:48, 16:48] = 200.0 + rng.normal(0, 5, size=(32, 32, 32))
    aff = np.eye(4)
    nib.save(nib.Nifti1Image(data, aff), path)
    return path


def _template(path: Path) -> Path:
    # Same grid size as the synthetic head so rigid registration stays well-posed in tests.
    data = np.zeros((64, 64, 64), dtype=np.float32)
    data[14:-14, 14:-14, 14:-14] = 25.0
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

        def fake_run(cmd: list[str], **_kwargs: object) -> object:
            seen.append(cmd)
            # HD-BET 2.x writes the stripped volume to -o.
            dest = Path(cmd[cmd.index("-o") + 1])
            assert str(dest).endswith(".nii.gz")
            shutil.copyfile(raw, dest)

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
    def test_damaged_checkpoint_is_rejected(self, tmp_path: Path) -> None:
        source = tmp_path / "input.nii.gz"
        output = tmp_path / "output.nii.gz"
        source.write_bytes(b"input")
        output.write_bytes(b"output")
        checkpoints = StageCheckpoints(tmp_path / "checkpoint", {"config": "original"})
        cached = checkpoints.save("orient", source, output)
        cached.write_bytes(b"damaged")
        with pytest.raises(RuntimeError, match="incompatible or damaged"):
            checkpoints.load("orient", source)

    def test_the_reference_visit_restores_its_own_reference(self, tmp_path: Path) -> None:
        """The visit that makes the subject reference writes it on a fresh run, so on
        resume it restores its own snapshot, even over a reference an earlier, failed
        visit left behind."""
        source = tmp_path / "input.nii.gz"
        output = tmp_path / "output.nii.gz"
        reference = (tmp_path / "reference.nii.gz", tmp_path / "transform.tfm")
        source.write_bytes(b"input")
        output.write_bytes(b"output")
        for path in reference:
            path.write_bytes(b"reference")
        checkpoints = StageCheckpoints(tmp_path / "checkpoint", {"config": "original"})
        checkpoints.save("register", source, output, reference)
        reference[0].write_bytes(b"left by another visit")
        assert checkpoints.load("register", source, reference) is not None
        assert reference[0].read_bytes() == b"reference"

    def test_a_damaged_reference_snapshot_is_rejected(self, tmp_path: Path) -> None:
        source = tmp_path / "input.nii.gz"
        output = tmp_path / "output.nii.gz"
        reference = (tmp_path / "reference.nii.gz", tmp_path / "transform.tfm")
        source.write_bytes(b"input")
        output.write_bytes(b"output")
        for path in reference:
            path.write_bytes(b"reference")
        checkpoints = StageCheckpoints(tmp_path / "checkpoint", {"config": "original"})
        checkpoints.save("register", source, output, reference)
        (tmp_path / "checkpoint" / "register_reference_0").write_bytes(b"damaged")
        with pytest.raises(RuntimeError, match="damaged reference checkpoint"):
            checkpoints.load("register", source, reference)

    def test_resume_after_a_first_visit_failed_past_registration(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A subject's first visit registers (saving itself as the reference), then fails
        at brain extraction; the second visit becomes the reference. Rerunning the
        subject, as a resume does, must reach the same outcome rather than stop on a
        reference conflict that a fresh run would never meet."""
        from oasis_dl.preprocessing import pipeline

        template = _template(tmp_path / "template.nii.gz")
        visits = []
        for index in range(3):
            path = _synthetic_brain(tmp_path / f"visit{index}.nii.gz")
            image = nib.load(path)
            # Different intensities, so each visit's saved reference differs.
            data = np.asarray(image.dataobj, dtype=np.float32) * (1 + 0.1 * index)
            nib.save(nib.Nifti1Image(data, image.affine), path)
            visits.append(path)
        config = PreprocessingConfig(
            volume_shape=(32, 32, 32),
            template_path=template,
            allow_dev_skull_strip=True,
            brain_extraction="otsu",
            registration_iterations=20,
        )
        reference = SubjectReference.in_directory(tmp_path / "reference")
        original_extract = pipeline._stage_brain_extract
        failing = {"visit": -1}

        def extract(input_path: Path, output_path: Path, cfg: object) -> pipeline.StageResult:
            if failing["visit"] == 0:
                return pipeline.StageResult(
                    stage=Stage.BRAIN_EXTRACT, succeeded=False, message="hd-bet failed"
                )
            return original_extract(input_path, output_path, cfg)  # type: ignore[arg-type]

        monkeypatch.setattr(pipeline, "_stage_brain_extract", extract)

        def run_subject() -> list[bool]:
            # The preprocess CLI's per-subject loop: the first visit to succeed becomes
            # the reference; later visits register to it.
            have_reference = False
            outcome = []
            for index, scan in enumerate(visits):
                failing["visit"] = index
                results = preprocess_session(
                    scan,
                    tmp_path / f"out{index}.nii.gz",
                    config,
                    within_subject_reference=reference if have_reference else None,
                    save_reference_to=None if have_reference else reference,
                    checkpoint_dir=tmp_path / "checkpoints" / f"visit{index}",
                )
                succeeded = bool(results) and results[-1].succeeded
                outcome.append(succeeded)
                have_reference = have_reference or succeeded
            return outcome

        assert run_subject() == [False, True, True]
        first_reference = reference.brain_path.read_bytes()
        assert run_subject() == [False, True, True]
        assert reference.brain_path.read_bytes() == first_reference

    def test_resumes_completed_stages_and_restores_reference(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from oasis_dl.preprocessing import pipeline

        raw = _synthetic_brain(tmp_path / "raw.nii.gz")
        template = _template(tmp_path / "template.nii.gz")
        config = PreprocessingConfig(
            volume_shape=(32, 32, 32),
            template_path=template,
            allow_dev_skull_strip=True,
            brain_extraction="otsu",
            registration_iterations=20,
        )
        reference = SubjectReference.in_directory(tmp_path / "reference")
        checkpoint = tmp_path / "checkpoint"
        original_extract = pipeline._stage_brain_extract

        def crash(*args: object) -> pipeline.StageResult:
            raise RuntimeError("simulated interruption")

        monkeypatch.setattr(pipeline, "_stage_brain_extract", crash)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            preprocess_session(
                raw,
                tmp_path / "out.nii.gz",
                config,
                save_reference_to=reference,
                checkpoint_dir=checkpoint,
            )
        assert reference.exists()
        reference.brain_path.unlink()
        reference.transform_path.unlink()

        def no_repeated_n4(*args: object) -> pipeline.StageResult:
            raise AssertionError("N4 was repeated")

        monkeypatch.setattr(pipeline, "_stage_n4", no_repeated_n4)
        monkeypatch.setattr(pipeline, "_stage_brain_extract", original_extract)
        resumed = preprocess_session(
            raw,
            tmp_path / "out.nii.gz",
            config,
            save_reference_to=reference,
            checkpoint_dir=checkpoint,
        )
        assert all(result.succeeded for result in resumed)
        assert reference.exists()
        assert "checkpoint" in resumed[0].message
        assert "checkpoint" in resumed[1].message
        assert "checkpoint" in resumed[2].message
        assert nib.load(tmp_path / "out.nii.gz").shape == (32, 32, 32)

    def test_changed_input_refuses_stale_checkpoints(self, tmp_path: Path) -> None:
        raw = _synthetic_brain(tmp_path / "raw.nii.gz")
        template = _template(tmp_path / "template.nii.gz")
        config = PreprocessingConfig(
            volume_shape=(32, 32, 32),
            template_path=template,
            allow_dev_skull_strip=True,
            brain_extraction="otsu",
            registration_iterations=20,
        )
        checkpoint = tmp_path / "checkpoint"
        output = tmp_path / "out.nii.gz"
        assert all(
            result.succeeded
            for result in preprocess_session(raw, output, config, checkpoint_dir=checkpoint)
        )
        nib.save(nib.Nifti1Image(np.ones((64, 64, 64)), np.eye(4)), raw)
        with pytest.raises(RuntimeError, match="incompatible or damaged"):
            preprocess_session(raw, output, config, checkpoint_dir=checkpoint)

    def test_prepared_n4_matches_normal_processing(self, tmp_path: Path) -> None:
        from oasis_dl.preprocessing import pipeline

        raw = _synthetic_brain(tmp_path / "raw.nii.gz")
        template = _template(tmp_path / "template.nii.gz")
        oriented = tmp_path / "oriented.nii.gz"
        corrected = tmp_path / "corrected.nii.gz"
        assert pipeline._stage_orient(raw, oriented).succeeded
        assert pipeline._stage_n4(oriented, corrected).succeeded
        cfg = PreprocessingConfig(
            volume_shape=(32, 32, 32),
            template_path=template,
            registration_target="template",
            allow_dev_skull_strip=True,
            brain_extraction="otsu",
            registration_iterations=20,
        )
        normal = tmp_path / "normal.nii.gz"
        reused = tmp_path / "reused.nii.gz"
        normal_results = preprocess_session(raw, normal, cfg)
        reused_results = preprocess_session(raw, reused, cfg, prepared_n4_path=corrected)
        assert all(result.succeeded for result in normal_results)
        assert all(result.succeeded for result in reused_results)
        assert [result.stage for result in normal_results] == [
            result.stage for result in reused_results
        ]
        np.testing.assert_allclose(
            nib.load(normal).get_fdata(), nib.load(reused).get_fdata(), atol=1e-4, rtol=1e-4
        )

    def test_missing_prepared_n4_fails(self, tmp_path: Path) -> None:
        raw = _synthetic_brain(tmp_path / "raw.nii.gz")
        result = preprocess_session(
            raw,
            tmp_path / "out.nii.gz",
            PreprocessingConfig(),
            prepared_n4_path=tmp_path / "missing.nii.gz",
        )
        assert len(result) == 1
        assert result[0].stage is Stage.BIAS_CORRECT
        assert not result[0].succeeded

    def test_orient_rejects_a_file_with_no_orientation_in_its_header(self, tmp_path: Path) -> None:
        """qform_code and sform_code both 0 means the file never claimed an orientation —
        nibabel's affine is a guessed fallback, not metadata (found via a real raw
        session in the cohort whose header is exactly this)."""
        from oasis_dl.preprocessing import pipeline

        raw = tmp_path / "no_orientation.nii.gz"
        hdr = nib.Nifti1Header()
        hdr.set_data_shape((8, 8, 8))
        hdr.set_data_dtype(np.float32)
        hdr.set_qform(None, code=0)
        hdr.set_sform(None, code=0)
        img = nib.Nifti1Image(np.ones((8, 8, 8), dtype=np.float32), None, header=hdr)
        nib.save(img, raw)
        result = pipeline._stage_orient(raw, tmp_path / "oriented.nii.gz")
        assert not result.succeeded
        assert result.message == "no orientation in header"

    @pytest.mark.parametrize(
        ("shape", "zooms", "reason"),
        [
            ((256, 256, 1), (1.0, 1.0, 1.0), "not a 3D volume"),
            ((256, 256), (1.0, 1.0), "not a 3D volume"),
            ((176, 256, 20), (1.0, 1.0, 12.0), "coarser than 3.0 mm"),
        ],
    )
    def test_orient_rejects_a_slice_or_a_thick_slice_scan(
        self, tmp_path: Path, shape: tuple[int, ...], zooms: tuple[float, ...], reason: str
    ) -> None:
        """A single slice, or slices 12 mm thick, were found among the real raw scans.
        Neither can become a 96^3 brain comparable to the rest, so both fail up front."""
        from oasis_dl.preprocessing import pipeline

        raw = tmp_path / "odd.nii.gz"
        img = nib.Nifti1Image(np.ones(shape, dtype=np.float32), np.eye(4))
        img.header.set_zooms(zooms)
        nib.save(img, raw)
        result = pipeline._stage_orient(raw, tmp_path / "oriented.nii.gz")
        assert not result.succeeded
        assert reason in result.message

    def test_a_normal_t1w_header_has_no_problem(self) -> None:
        from oasis_dl.preprocessing.pipeline import raw_scan_problem

        img = nib.Nifti1Image(np.zeros((176, 256, 256), dtype=np.float32), np.eye(4))
        img.header.set_zooms((1.2, 1.0, 1.0))
        assert raw_scan_problem(img) is None

    def test_stage_order_registers_before_brain_extract(self, tmp_path: Path) -> None:
        raw = _synthetic_brain(tmp_path / "raw.nii.gz")
        template = _template(tmp_path / "template.nii.gz")
        cfg = PreprocessingConfig(
            volume_shape=(32, 32, 32),
            template_path=template,
            allow_dev_skull_strip=True,
            brain_extraction="otsu",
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
            brain_extraction="otsu",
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
            brain_extraction="otsu",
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


def _head(shape: tuple[int, int, int] = (64, 64, 64)) -> np.ndarray:
    """A smooth ellipsoid with an off-centre bright block, so rotation is visible.

    Includes a faint extracranial shell so register-before-strip (BrainIAC order) still
    leaves non-zero brain voxels after the Otsu fallback. The box is wider than the
    shell needs so resampling's edge interpolation (registration moves the content a
    little, even when correctly aligned) has margin to dissipate in before reaching the
    array boundary — a 48-voxel box left only 1 voxel of margin, which the registration
    fix's slightly different sub-voxel result was enough to spill over. The shell is
    also kept a clear minority of nonzero voxels, otherwise the otsu percentile sits
    right at the shell/core boundary, where that same dilution can tip it either way.
    """
    z, y, x = np.indices(shape, dtype=np.float32)
    cz, cy, cx = (s // 2 for s in shape)
    shell = ((x - cx) / 17) ** 2 + ((y - cy) / 20) ** 2 + ((z - cz) / 16) ** 2 <= 1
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
        # the first. In the right order the correlation is about 0.9997; with the two
        # transforms composed in the wrong order it falls to about 0.986.
        data = _head()
        centre = _shift(-32, -32, -32)
        nib.save(nib.Nifti1Image(data, centre), tmp_path / "template.nii.gz")
        first = _shift(4, -3, 2) @ _rotate_z(8) @ centre
        second = _shift(-3, 5, 1) @ _rotate_z(-10) @ first
        nib.save(nib.Nifti1Image(data, first), tmp_path / "first.nii.gz")
        nib.save(nib.Nifti1Image(data, second), tmp_path / "second.nii.gz")
        cfg = PreprocessingConfig(
            volume_shape=(32, 32, 32),
            template_path=tmp_path / "template.nii.gz",
            allow_dev_skull_strip=True,
            brain_extraction="otsu",
            # Properly scaled rotation/translation steps converge more conservatively
            # than the pre-fix unscaled optimizer; this test's tight correlation bar
            # needs a larger budget to reach it (plateaus around 0.998 by 500 iters).
            registration_iterations=500,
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
        assert _correlation(tmp_path / "first_out.nii.gz", tmp_path / "second_out.nii.gz") > 0.995

    def test_registration_aligns_a_head_off_centre_in_its_field_of_view(
        self, tmp_path: Path
    ) -> None:
        """Regression test for the bug visual QC caught on real subjects: every stage
        reported success while the head came out rotated. Real scans place the head
        off-centre in a larger field of view (the neck below it). The old registration
        started from the centre of the image box rather than the head, and took steps
        in radians and millimetres as if they were one unit; on this input it ends far
        from the template (correlation about -0.07). Fixed by the MOMENTS initializer
        and ``SetOptimizerScalesFromPhysicalShift`` in ``_rigid_transform``."""
        import SimpleITK as sitk  # noqa: N813

        from oasis_dl.preprocessing.pipeline import _rigid_transform

        head = _head()
        nib.save(nib.Nifti1Image(head, _shift(-32, -32, -32)), tmp_path / "template.nii.gz")
        field = np.zeros((128, 128, 128), dtype=np.float32)
        field[0:64, 32:96, 32:96] = head  # at one edge of the box, not its centre
        visit = nib.Nifti1Image(field, _rotate_z(15) @ _shift(-64, -64, -64))
        nib.save(visit, tmp_path / "visit.nii.gz")

        template_img = sitk.ReadImage(str(tmp_path / "template.nii.gz"), sitk.sitkFloat32)
        visit_img = sitk.ReadImage(str(tmp_path / "visit.nii.gz"), sitk.sitkFloat32)
        transform = _rigid_transform(template_img, visit_img, iterations=80)
        resampled = sitk.Resample(
            visit_img, template_img, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32
        )
        aligned = sitk.GetArrayFromImage(resampled)
        expected = sitk.GetArrayFromImage(template_img)
        correlation = float(np.corrcoef(aligned.ravel(), expected.ravel())[0, 1])
        assert correlation > 0.95

    def test_missing_reference_fails_the_register_stage(self, tmp_path: Path) -> None:
        raw = _synthetic_brain(tmp_path / "raw.nii.gz")
        cfg = PreprocessingConfig(
            volume_shape=(32, 32, 32),
            template_path=_template(tmp_path / "template.nii.gz"),
            allow_dev_skull_strip=True,
            brain_extraction="otsu",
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
        cfg = PreprocessingConfig(
            registration_target=target, allow_dev_skull_strip=True, brain_extraction="otsu"
        )
        with pytest.raises(ValueError):
            preprocess_session(
                tmp_path / "raw.nii.gz",
                tmp_path / "out.nii.gz",
                cfg,
                within_subject_reference=reference if use else None,
                save_reference_to=reference if save else None,
            )


class TestRegistrationStudyPreparation:
    def test_comparison_cli_enables_recovery(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import json

        from omegaconf import OmegaConf

        from oasis_dl.cli import compare_registration
        from oasis_dl.preprocessing import pipeline

        subject = "SYNTHETIC"
        study = tmp_path / "manifests" / "registration_study"
        study.mkdir(parents=True)
        (study / "subjects.txt").write_text(subject + "\n", encoding="utf-8")
        for day in (1, 2):
            anat = tmp_path / "oasis3_download" / "scans" / f"{subject}_MR_d{day:04d}" / "anat"
            anat.mkdir(parents=True)
            _synthetic_brain(anat / "scan_T1w.nii.gz")
        template = _template(tmp_path / "template.nii.gz")
        monkeypatch.setenv("OASIS_ROOT", str(tmp_path))
        monkeypatch.setenv("BRAINIAC_TEMPLATE", str(template))
        monkeypatch.delenv("OASIS_PREPROCESS_CHECKPOINTS", raising=False)
        monkeypatch.setenv("OASIS_ALLOW_DEV_SKULL_STRIP", "1")
        monkeypatch.setattr(
            pipeline,
            "_run_hd_bet",
            lambda *args: pipeline.StageResult(Stage.BRAIN_EXTRACT, False, "test fallback"),
        )
        cfg = OmegaConf.create({"data": {"volume_shape": [32, 32, 32]}})
        compare_registration.main.__wrapped__(cfg)
        report_path = study / "registration_comparison.json"
        first = json.loads(report_path.read_text(encoding="utf-8"))
        assert first["subjects"][0]["n_visits_paired"] == 2
        assert (study / "_checkpoints").is_dir()

        def unexpected_n4(*args: object) -> pipeline.StageResult:
            raise AssertionError("N4 was repeated")

        monkeypatch.setattr(pipeline, "_stage_n4", unexpected_n4)
        compare_registration.main.__wrapped__(cfg)
        assert json.loads(report_path.read_text(encoding="utf-8")) == first

    def test_checkpointed_comparison_reuses_both_arms(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from oasis_dl.preprocessing import pipeline, registration_study

        scans = []
        for day in (1, 2):
            anat = tmp_path / f"SYNTHETIC_MR_d{day:04d}" / "anat"
            anat.mkdir(parents=True)
            scans.append(_synthetic_brain(anat / "scan_T1w.nii.gz"))
        config = PreprocessingConfig(
            volume_shape=(32, 32, 32),
            template_path=_template(tmp_path / "template.nii.gz"),
            allow_dev_skull_strip=True,
            brain_extraction="otsu",
            registration_iterations=20,
        )
        kwargs = {
            "subject_id": "synthetic",
            "raw_scan_paths": scans,
            "output_dir": tmp_path / "study",
            "checkpoint_dir": tmp_path / "checkpoints",
            "config": config,
        }
        first = registration_study.compare_registration_strategies(**kwargs)
        assert first.mean_absolute_diff_template is not None
        assert first.mean_absolute_diff_within_subject is not None

        def unexpected_n4(*args: object) -> pipeline.StageResult:
            raise AssertionError("N4 was repeated")

        monkeypatch.setattr(pipeline, "_stage_n4", unexpected_n4)
        second = registration_study.compare_registration_strategies(**kwargs)
        assert second == first

    def test_prepares_each_visit_once_for_both_arms(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from oasis_dl.preprocessing import pipeline, registration_study

        scans = []
        for day in (1, 2):
            anat = tmp_path / f"SYNTHETIC_MR_d{day:04d}" / "anat"
            anat.mkdir(parents=True)
            scans.append(_synthetic_brain(anat / "scan_T1w.nii.gz"))
        template = _template(tmp_path / "template.nii.gz")
        calls = 0
        original_n4 = registration_study._stage_n4

        def count_n4(input_path: Path, output_path: Path) -> pipeline.StageResult:
            nonlocal calls
            calls += 1
            return original_n4(input_path, output_path)

        def unexpected_n4(input_path: Path, output_path: Path) -> pipeline.StageResult:
            raise AssertionError("an arm repeated N4")

        monkeypatch.setattr(registration_study, "_stage_n4", count_n4)
        monkeypatch.setattr(pipeline, "_stage_n4", unexpected_n4)
        result = registration_study.compare_registration_strategies(
            subject_id="synthetic",
            raw_scan_paths=scans,
            output_dir=tmp_path / "study",
            config=PreprocessingConfig(
                volume_shape=(32, 32, 32),
                template_path=template,
                allow_dev_skull_strip=True,
                brain_extraction="otsu",
                registration_iterations=20,
            ),
        )
        assert calls == len(scans)
        assert result.mean_absolute_diff_template is not None
        assert result.mean_absolute_diff_within_subject is not None


class TestPreprocessCliRecovery:
    def test_interrupted_run_restores_stages_and_updates_manifest(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import pandas as pd
        from omegaconf import OmegaConf

        from oasis_dl.cli import preprocess
        from oasis_dl.data.manifest import read_manifest, write_manifest
        from oasis_dl.preprocessing import pipeline

        subject = "SYNTHETIC"
        records = []
        for day in (1, 2):
            session = f"{subject}_MR_d{day:04d}"
            anat = tmp_path / "oasis3_download" / "scans" / session / "anat"
            anat.mkdir(parents=True)
            scan = _synthetic_brain(anat / "scan_T1w.nii.gz")
            records.append(
                {
                    "subject_id": subject,
                    "session_id": session,
                    "partition": "train",
                    "days_from_entry": day,
                    "scan_path": str(scan),
                    "label": 0,
                    "is_target_visit": day == 2,
                    "exclusion_reason": "",
                }
            )
        manifest = tmp_path / "cohort.csv"
        write_manifest(pd.DataFrame(records), manifest)
        template = _template(tmp_path / "template.nii.gz")
        monkeypatch.setenv("OASIS_ROOT", str(tmp_path))
        monkeypatch.setenv("BRAINIAC_TEMPLATE", str(template))
        monkeypatch.delenv("OASIS_PREPROCESS_CHECKPOINTS", raising=False)
        monkeypatch.setenv("OASIS_ALLOW_DEV_SKULL_STRIP", "1")
        monkeypatch.setattr(
            pipeline,
            "_run_hd_bet",
            lambda *args: pipeline.StageResult(Stage.BRAIN_EXTRACT, False, "test fallback"),
        )
        monkeypatch.setattr(preprocess, "write_orthographic_montage", lambda *args, **kwargs: None)
        cfg = OmegaConf.create(
            {
                "data": {
                    "manifest_path": str(manifest),
                    "volume_shape": [32, 32, 32],
                    "voxel_size_mm": [2, 2, 2],
                    "registration_target": "within_subject_then_template",
                }
            }
        )
        original_extract = pipeline._stage_brain_extract
        original_n4 = pipeline._stage_n4
        n4_calls = 0
        extract_calls = 0

        def count_n4(input_path: Path, output_path: Path) -> pipeline.StageResult:
            nonlocal n4_calls
            n4_calls += 1
            return original_n4(input_path, output_path)

        def interrupt(*args: object) -> pipeline.StageResult:
            nonlocal extract_calls
            extract_calls += 1
            if extract_calls == 2:
                raise RuntimeError("simulated interruption")
            return original_extract(*args)

        monkeypatch.setattr(pipeline, "_stage_n4", count_n4)
        monkeypatch.setattr(pipeline, "_stage_brain_extract", interrupt)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            preprocess.main.__wrapped__(cfg)
        assert n4_calls == 2
        partial = read_manifest(manifest)
        assert Path(partial.iloc[0]["scan_path"]) == preprocess._preprocessed_output(
            tmp_path, subject, records[0]["session_id"]
        )
        assert partial.iloc[1]["scan_path"] == records[1]["scan_path"]
        monkeypatch.setattr(pipeline, "_stage_brain_extract", original_extract)
        preprocess.main.__wrapped__(cfg)
        assert n4_calls == 2
        updated = read_manifest(manifest)
        assert all(Path(path).is_file() for path in updated["scan_path"])
        assert (manifest.with_suffix(".csv.bak")).is_file()
