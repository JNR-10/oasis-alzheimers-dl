"""The seven-stage MRI preprocessing pipeline of docs/protocol/preprocessing.md.

Runs over the sampled subjects only (ADR-0010). Stage order follows ADR-0011: orient,
N4, HD-BET, rigid registration to the BrainIAC template, resize to 96³, z-score.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk  # noqa: N813
from nibabel.orientations import (
    apply_orientation,
    axcodes2ornt,
    inv_ornt_aff,
    io_orientation,
    ornt_transform,
)
from scipy.ndimage import zoom

log = logging.getLogger(__name__)

PIPELINE_VERSION = "0.1.0+adr0011"
"""Recorded with every preprocess run and result (issue #15 acceptance)."""

_LAS = axcodes2ornt(("L", "A", "S"))


class Stage(str, Enum):
    """The pipeline stages, in order."""

    ORIENT = "orient"
    BIAS_CORRECT = "bias_correct"
    BRAIN_EXTRACT = "brain_extract"
    REGISTER = "register"
    RESAMPLE = "resample"
    CROP_PAD = "crop_pad"
    NORMALIZE_INTENSITY = "normalize_intensity"


@dataclass(frozen=True)
class PreprocessingConfig:
    """Pipeline parameters, identical for every arm."""

    volume_shape: tuple[int, int, int] = (96, 96, 96)
    voxel_size_mm: tuple[float, float, float] | None = None
    registration_target: str = "within_subject_then_template"
    template_path: Path | None = None
    bias_correction: str = "n4"
    brain_extraction: str = "hd_bet"
    intensity_normalization: str = "zscore"
    allow_dev_skull_strip: bool = False
    """Test and registration-study only. Production runs must use HD-BET."""
    registration_iterations: int = 80


@dataclass
class StageResult:
    """What one stage did to one session."""

    stage: Stage
    succeeded: bool
    message: str = ""
    output_path: Path | None = None


def resolve_template_path(config: PreprocessingConfig) -> Path:
    if config.template_path is not None:
        path = Path(config.template_path)
    else:
        import os

        env = os.environ.get("BRAINIAC_TEMPLATE", "")
        if not env:
            root = os.environ.get("OASIS_ROOT", "")
            path = (
                Path(root) / "templates" / "brainiac_temp_head.nii.gz"
                if root
                else Path()
            )
        else:
            path = Path(env)
    if not path.is_file():
        raise FileNotFoundError(
            f"BrainIAC template not found at {path}. Set BRAINIAC_TEMPLATE or "
            f"PreprocessingConfig.template_path."
        )
    return path


def effective_voxel_size_mm(
    template_path: Path,
    output_shape: tuple[int, int, int] = (96, 96, 96),
) -> tuple[float, float, float]:
    """Anisotropic spacing after resize to ``output_shape`` (ADR-0011 / #15)."""
    header = nib.load(template_path)
    zooms = header.header.get_zooms()[:3]
    shape = header.shape[:3]
    return tuple(float(z * s / o) for z, s, o in zip(zooms, shape, output_shape, strict=True))


def preprocess_session(
    scan_path: Path,
    output_path: Path,
    config: PreprocessingConfig,
    *,
    within_subject_reference: Path | None = None,
) -> list[StageResult]:
    """Run every stage over one scan.

    Args:
        within_subject_reference: For ``within_subject_then_template``, the path to
            register against before the template step (typically the subject's earliest
            visit). Ignored when ``registration_target`` is ``template``.

    Returns:
        One result per stage attempted. Stops at the first failure.
    """
    results: list[StageResult] = []
    if not scan_path.is_file():
        results.append(
            StageResult(
                stage=Stage.ORIENT,
                succeeded=False,
                message=f"input scan not found: {scan_path}",
            )
        )
        return results

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="oasis_pre_", dir=output_path.parent) as tmp:
        work = Path(tmp)
        current = scan_path
        template_path = resolve_template_path(config)

        for stage in (
            Stage.ORIENT,
            Stage.BIAS_CORRECT,
            Stage.BRAIN_EXTRACT,
            Stage.REGISTER,
            Stage.RESAMPLE,
            Stage.CROP_PAD,
            Stage.NORMALIZE_INTENSITY,
        ):
            out = work / f"{stage.value}.nii.gz"
            if stage is Stage.CROP_PAD:
                # Resample and crop/pad are one code path to fixed 96³.
                result = _stage_resample_crop(
                    current,
                    out,
                    config,
                    template_path=template_path,
                )
                if not result.succeeded:
                    results.append(
                        StageResult(
                            stage=stage,
                            succeeded=False,
                            message=result.message,
                        )
                    )
                    return results
                current = out
                results.append(
                    StageResult(
                        stage=Stage.RESAMPLE,
                        succeeded=True,
                        output_path=out,
                        message=result.message,
                    )
                )
                results.append(
                    StageResult(
                        stage=stage,
                        succeeded=True,
                        output_path=out,
                        message="fixed 96³ grid",
                    )
                )
                continue

            if stage is Stage.RESAMPLE:
                continue

            if stage is Stage.REGISTER:
                result = _stage_register(
                    current,
                    out,
                    config,
                    template_path=template_path,
                    within_subject_reference=within_subject_reference,
                )
            elif stage is Stage.BIAS_CORRECT:
                result = _stage_n4(current, out)
            elif stage is Stage.BRAIN_EXTRACT:
                result = _stage_brain_extract(current, out, config)
            elif stage is Stage.ORIENT:
                result = _stage_orient(current, out)
            elif stage is Stage.NORMALIZE_INTENSITY:
                result = _stage_normalize(current, output_path, config)
            else:
                raise RuntimeError(f"unknown stage {stage}")

            results.append(result)
            if not result.succeeded:
                return results
            current = result.output_path or out

    return results


def _stage_orient(input_path: Path, output_path: Path) -> StageResult:
    try:
        img = nib.load(input_path)
        orig = io_orientation(img.affine)
        xform = ornt_transform(orig, _LAS)
        data = apply_orientation(img.get_fdata(dtype=np.float32), xform)
        new_affine = img.affine @ inv_ornt_aff(xform, img.shape)
        out_img = nib.Nifti1Image(data, new_affine, img.header)
        nib.save(out_img, output_path)
        return StageResult(stage=Stage.ORIENT, succeeded=True, output_path=output_path)
    except Exception as exc:
        return StageResult(stage=Stage.ORIENT, succeeded=False, message=str(exc))


def _stage_n4(input_path: Path, output_path: Path) -> StageResult:
    try:
        image = sitk.ReadImage(str(input_path), sitk.sitkFloat32)
        mask = sitk.OtsuThreshold(image, 0, 1, 200)
        corrector = sitk.N4BiasFieldCorrectionImageFilter()
        corrected = corrector.Execute(image, mask)
        sitk.WriteImage(corrected, str(output_path))
        return StageResult(
            stage=Stage.BIAS_CORRECT,
            succeeded=True,
            output_path=output_path,
        )
    except Exception as exc:
        return StageResult(
            stage=Stage.BIAS_CORRECT,
            succeeded=False,
            message=str(exc),
        )


def _hd_bet_device() -> str:
    """Prefer CUDA when present (Niru timing pilot); allow override via HD_BET_DEVICE."""
    import os

    override = os.environ.get("HD_BET_DEVICE", "").strip()
    if override:
        return override
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def _run_hd_bet(input_path: Path, output_path: Path) -> StageResult:
    stem = output_path.with_suffix("").with_suffix("")
    cmd = [
        "hd-bet",
        "-i",
        str(input_path),
        "-o",
        str(stem),
        "-device",
        _hd_bet_device(),
        "--disable_tta",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return StageResult(
            stage=Stage.BRAIN_EXTRACT,
            succeeded=False,
            message="hd-bet not found on PATH",
        )
    if proc.returncode != 0:
        return StageResult(
            stage=Stage.BRAIN_EXTRACT,
            succeeded=False,
            message=(proc.stderr or proc.stdout or "hd-bet failed").strip()[:500],
        )
    candidates = [stem.with_name(stem.name + "_bet.nii.gz"), stem.with_suffix(".nii.gz")]
    bet_out = next((p for p in candidates if p.is_file()), None)
    if bet_out is None:
        return StageResult(
            stage=Stage.BRAIN_EXTRACT,
            succeeded=False,
            message="hd-bet produced no output volume",
        )
    shutil.copyfile(bet_out, output_path)
    return StageResult(
        stage=Stage.BRAIN_EXTRACT,
        succeeded=True,
        output_path=output_path,
    )


def _run_otsu_strip(input_path: Path, output_path: Path) -> StageResult:
    try:
        img = nib.load(input_path)
        data = img.get_fdata(dtype=np.float32)
        nonzero = data[data > 0]
        if nonzero.size == 0:
            return StageResult(
                stage=Stage.BRAIN_EXTRACT,
                succeeded=False,
                message="empty volume",
            )
        thresh = float(np.percentile(nonzero, 60))
        masked = data.copy()
        masked[data < thresh] = 0.0
        nib.save(nib.Nifti1Image(masked, img.affine, img.header), output_path)
        return StageResult(
            stage=Stage.BRAIN_EXTRACT,
            succeeded=True,
            output_path=output_path,
            message="dev otsu strip (not HD-BET)",
        )
    except Exception as exc:
        return StageResult(
            stage=Stage.BRAIN_EXTRACT,
            succeeded=False,
            message=str(exc),
        )


def _stage_brain_extract(
    input_path: Path,
    output_path: Path,
    config: PreprocessingConfig,
) -> StageResult:
    if config.brain_extraction == "hd_bet":
        result = _run_hd_bet(input_path, output_path)
        if result.succeeded or not config.allow_dev_skull_strip:
            return result
        log.warning(
            "HD-BET failed or missing; allow_dev_skull_strip=True — using otsu strip"
        )
    if config.allow_dev_skull_strip or config.brain_extraction == "otsu":
        return _run_otsu_strip(input_path, output_path)
    return StageResult(
        stage=Stage.BRAIN_EXTRACT,
        succeeded=False,
        message="brain extraction requires HD-BET (set allow_dev_skull_strip only in tests)",
    )


def _rigid_register(
    fixed_path: Path,
    moving_path: Path,
    output_path: Path,
    *,
    iterations: int = 80,
) -> None:
    fixed = sitk.ReadImage(str(fixed_path), sitk.sitkFloat32)
    moving = sitk.ReadImage(str(moving_path), sitk.sitkFloat32)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(32)
    reg.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-6, iterations)
    reg.SetInterpolator(sitk.sitkLinear)
    initial = sitk.CenteredTransformInitializer(
        fixed,
        moving,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    reg.SetInitialTransform(initial, inPlace=False)
    transform = reg.Execute(fixed, moving)
    resampled = sitk.Resample(
        moving,
        fixed,
        transform,
        sitk.sitkLinear,
        0.0,
        moving.GetPixelID(),
    )
    sitk.WriteImage(resampled, str(output_path))


def _stage_register(
    input_path: Path,
    output_path: Path,
    config: PreprocessingConfig,
    *,
    template_path: Path,
    within_subject_reference: Path | None,
) -> StageResult:
    try:
        moving = input_path
        if (
            config.registration_target == "within_subject_then_template"
            and within_subject_reference is not None
            and within_subject_reference.is_file()
            and within_subject_reference != input_path
        ):
            interim = output_path.with_name(output_path.stem + "_within.nii.gz")
            _rigid_register(
                within_subject_reference,
                moving,
                interim,
                iterations=config.registration_iterations,
            )
            moving = interim
        _rigid_register(
            template_path,
            moving,
            output_path,
            iterations=config.registration_iterations,
        )
        return StageResult(stage=Stage.REGISTER, succeeded=True, output_path=output_path)
    except Exception as exc:
        return StageResult(stage=Stage.REGISTER, succeeded=False, message=str(exc))


def _stage_resample_crop(
    input_path: Path,
    output_path: Path,
    config: PreprocessingConfig,
    *,
    template_path: Path,
) -> StageResult:
    try:
        img = nib.load(input_path)
        data = img.get_fdata(dtype=np.float32)
        target = config.volume_shape
        factors = [t / s for t, s in zip(target, data.shape, strict=True)]
        resized = zoom(data, factors, order=1)
        # Template is already 96³-relevant shape after registration; pad/crop to exact.
        out = np.zeros(target, dtype=np.float32)
        slices = tuple(slice(0, min(resized.shape[i], target[i])) for i in range(3))
        out[slices] = resized[slices]
        spacing = effective_voxel_size_mm(template_path, target)
        aff = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
        nib.save(nib.Nifti1Image(out, aff), output_path)
        return StageResult(
            stage=Stage.RESAMPLE,
            succeeded=True,
            output_path=output_path,
            message=f"resized to {target}",
        )
    except Exception as exc:
        return StageResult(stage=Stage.RESAMPLE, succeeded=False, message=str(exc))


def _stage_normalize(
    input_path: Path,
    output_path: Path,
    config: PreprocessingConfig,
) -> StageResult:
    if config.intensity_normalization != "zscore":
        return StageResult(
            stage=Stage.NORMALIZE_INTENSITY,
            succeeded=False,
            message=f"unsupported normalization {config.intensity_normalization}",
        )
    try:
        img = nib.load(input_path)
        data = img.get_fdata(dtype=np.float32)
        mask = data != 0
        if not mask.any():
            return StageResult(
                stage=Stage.NORMALIZE_INTENSITY,
                succeeded=False,
                message="no brain voxels to normalize",
            )
        vals = data[mask]
        std = float(vals.std())
        if std < 1e-8:
            return StageResult(
                stage=Stage.NORMALIZE_INTENSITY,
                succeeded=False,
                message="zero variance brain intensities",
            )
        data = data.copy()
        data[mask] = (vals - float(vals.mean())) / std
        nib.save(nib.Nifti1Image(data, img.affine, img.header), output_path)
        return StageResult(
            stage=Stage.NORMALIZE_INTENSITY,
            succeeded=True,
            output_path=output_path,
        )
    except Exception as exc:
        return StageResult(
            stage=Stage.NORMALIZE_INTENSITY,
            succeeded=False,
            message=str(exc),
        )
