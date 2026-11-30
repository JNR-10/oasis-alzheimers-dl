"""The seven-stage MRI preprocessing pipeline of docs/protocol/preprocessing.md.

Runs over the sampled subjects only (ADR-0010). Stage order matches BrainIAC's published
script and ADR-0011's tools: orient → N4 → rigid register to ``temp_head`` → HD-BET →
resize to 96³ → z-score. The template is a full head, so registration runs before
skull-stripping. Under ``within_subject_then_template`` (ADR-0012, proposed) a subject's
later visits reach the template through its first visit; see :class:`SubjectReference`.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import cast

import nibabel as nib
import numpy as np
import scipy
import SimpleITK as sitk  # noqa: N813
from nibabel.orientations import (
    apply_orientation,
    axcodes2ornt,
    inv_ornt_aff,
    io_orientation,
    ornt_transform,
)
from scipy.ndimage import zoom

from oasis_dl.preprocessing.checkpoints import StageCheckpoints
from oasis_dl.utils.files import atomic_copy, file_hash

log = logging.getLogger(__name__)

PIPELINE_VERSION = "0.1.2+registration-scale-fix"
"""Recorded with every preprocess run and result (issue #15 acceptance)."""

_LAS = axcodes2ornt(("L", "A", "S"))
_REGISTRATION_TARGETS = frozenset({"template", "within_subject_then_template"})


def load_nifti(path: Path) -> nib.Nifti1Image:
    """``nib.load`` typed as the NIfTI image every stage reads and writes."""
    return cast("nib.Nifti1Image", nib.load(path))


class Stage(str, Enum):
    """The pipeline stages, in BrainIAC order (register before strip)."""

    ORIENT = "orient"
    BIAS_CORRECT = "bias_correct"
    REGISTER = "register"
    BRAIN_EXTRACT = "brain_extract"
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


@dataclass(frozen=True)
class SubjectReference:
    """The visit a subject's later visits are aligned to (ADR-0012).

    Saved when the subject's first visit is preprocessed under
    ``within_subject_then_template`` and reused for every later visit, so all of a
    subject's visits share one alignment to the template.

    Attributes:
        brain_path: That visit after N4 (still a full head), on its own native grid.
            Later visits register to this image before the composite carries them onto
            the template — matching BrainIAC's full-head ``temp_head`` target.
        transform_path: Its rigid transform from template space to its own space, as
            SimpleITK writes it.
    """

    brain_path: Path
    transform_path: Path

    @classmethod
    def in_directory(cls, directory: Path) -> SubjectReference:
        return cls(directory / "brain.nii.gz", directory / "to_template.tfm")

    def exists(self) -> bool:
        return self.brain_path.is_file() and self.transform_path.is_file()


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
            path = Path(root) / "templates" / "brainiac_temp_head.nii.gz" if root else Path()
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
    template = load_nifti(template_path)
    zooms = template.header.get_zooms()[:3]
    shape = template.shape[:3]
    x, y, z = (float(m * s / o) for m, s, o in zip(zooms, shape, output_shape, strict=True))
    return (x, y, z)


def preprocess_session(
    scan_path: Path,
    output_path: Path,
    config: PreprocessingConfig,
    *,
    within_subject_reference: SubjectReference | None = None,
    save_reference_to: SubjectReference | None = None,
    prepared_n4_path: Path | None = None,
    checkpoint_dir: Path | None = None,
) -> list[StageResult]:
    """Run every stage over one scan.

    Under ``within_subject_then_template`` a subject's first visit is registered to the
    template and saved as the reference (``save_reference_to``). Every later visit is
    registered to that reference and then carried to the template through the
    reference's own transform, in one resampling, so the alignment between a subject's
    visits is exactly the one measured between them. Under ``template`` each visit is
    registered to the template on its own and both arguments must be omitted.

    Args:
        within_subject_reference: The subject's reference visit, for later visits.
        save_reference_to: Where to save this visit as the subject's reference.
        prepared_n4_path: This scan after orientation and N4, for reuse between arms.
        checkpoint_dir: Private directory for validated stage outputs, or None to
            process without checkpointing. Do not share it between concurrent runs.

    Returns:
        One result per stage attempted. Stops at the first failure.

    Raises:
        ValueError: If both reference arguments are given, if either is given under
            ``template``, or if ``registration_target`` is unknown.
    """
    if config.registration_target not in _REGISTRATION_TARGETS:
        raise ValueError(
            f"unknown registration_target {config.registration_target!r}; "
            f"expected one of {sorted(_REGISTRATION_TARGETS)}"
        )
    if within_subject_reference is not None and save_reference_to is not None:
        raise ValueError("a visit either uses the subject reference or becomes it, not both")
    if config.registration_target == "template" and (
        within_subject_reference is not None or save_reference_to is not None
    ):
        raise ValueError("registration_target 'template' takes no subject reference")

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
    if prepared_n4_path is not None and not prepared_n4_path.is_file():
        return [
            StageResult(
                stage=Stage.BIAS_CORRECT,
                succeeded=False,
                message=f"prepared N4 input not found: {prepared_n4_path}",
            )
        ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="oasis_pre_", dir=output_path.parent) as tmp:
        work = Path(tmp)
        current = scan_path
        template_path = resolve_template_path(config)
        checkpoints = None
        if checkpoint_dir is not None:
            ref_hashes = None
            if within_subject_reference is not None:
                ref_hashes = [
                    file_hash(path) if path.is_file() else "missing"
                    for path in (
                        within_subject_reference.brain_path,
                        within_subject_reference.transform_path,
                    )
                ]
            hd_bet = shutil.which("hd-bet")
            checkpoints = StageCheckpoints(
                checkpoint_dir,
                {
                    "pipeline_version": PIPELINE_VERSION,
                    "pipeline_source": file_hash(Path(__file__)),
                    "config": repr(config),
                    "scan_hash": file_hash(scan_path),
                    "template_hash": file_hash(template_path),
                    "reference_hashes": ref_hashes,
                    "saves_reference": save_reference_to is not None,
                    "python": sys.version,
                    "numpy": np.__version__,
                    "scipy": scipy.__version__,
                    "nibabel": nib.__version__,
                    "simpleitk": sitk.Version_VersionString(),
                    "hd_bet_executable": file_hash(Path(hd_bet)) if hd_bet else None,
                    "hd_bet_device": _hd_bet_device(),
                },
            )

        for stage in (
            Stage.ORIENT,
            Stage.BIAS_CORRECT,
            Stage.REGISTER,
            Stage.BRAIN_EXTRACT,
            Stage.RESAMPLE,
            Stage.CROP_PAD,
            Stage.NORMALIZE_INTENSITY,
        ):
            out = work / f"{stage.value}.nii.gz"
            if prepared_n4_path is not None and stage in (Stage.ORIENT, Stage.BIAS_CORRECT):
                current = prepared_n4_path
                results.append(
                    StageResult(
                        stage=stage,
                        succeeded=True,
                        output_path=prepared_n4_path,
                        message="reused orientation and N4 correction",
                    )
                )
                continue
            if stage is Stage.RESAMPLE:
                continue
            stage_input = current
            reference_paths = (
                (save_reference_to.brain_path, save_reference_to.transform_path)
                if stage is Stage.REGISTER and save_reference_to is not None
                else None
            )
            cached = (
                checkpoints.load(stage.value, stage_input, reference_paths)
                if checkpoints is not None
                else None
            )
            if cached is not None:
                current = cached
                if stage is Stage.NORMALIZE_INTENSITY:
                    atomic_copy(cached, output_path)
                    current = output_path
                if stage is Stage.CROP_PAD:
                    results.append(
                        StageResult(Stage.RESAMPLE, True, "resumed from checkpoint", cached)
                    )
                results.append(StageResult(stage, True, "resumed from checkpoint", current))
                continue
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
                current = (
                    checkpoints.save(stage.value, stage_input, out)
                    if checkpoints is not None
                    else out
                )
                results.append(
                    StageResult(
                        stage=Stage.RESAMPLE,
                        succeeded=True,
                        output_path=current,
                        message=result.message,
                    )
                )
                results.append(
                    StageResult(
                        stage=stage,
                        succeeded=True,
                        output_path=current,
                        message="fixed 96³ grid",
                    )
                )
                continue

            if stage is Stage.REGISTER:
                result = _stage_register(
                    current,
                    out,
                    config,
                    template_path=template_path,
                    within_subject_reference=within_subject_reference,
                    save_reference_to=save_reference_to,
                )
            elif stage is Stage.BIAS_CORRECT:
                result = _stage_n4(current, out)
            elif stage is Stage.BRAIN_EXTRACT:
                result = _stage_brain_extract(current, out, config)
            elif stage is Stage.ORIENT:
                result = _stage_orient(current, out)
            elif stage is Stage.NORMALIZE_INTENSITY:
                result = _stage_normalize(
                    current, out if checkpoints is not None else output_path, config
                )
            else:
                raise RuntimeError(f"unknown stage {stage}")

            if not result.succeeded:
                results.append(result)
                return results
            current = result.output_path or out
            if checkpoints is not None:
                current = checkpoints.save(stage.value, stage_input, current, reference_paths)
                if stage is Stage.NORMALIZE_INTENSITY:
                    atomic_copy(current, output_path)
                    current = output_path
                result.output_path = current
            results.append(result)

    return results


MIN_RAW_EXTENT_VOXELS = 32
"""A raw T1w volume narrower than this along any axis is a slice or a localizer."""

MAX_RAW_VOXEL_MM = 3.0
"""Coarsest voxel side accepted. OASIS-3 T1w scans are about 1 mm; a thick-slice scan
past this cannot be resampled into the same anatomy as the rest of the cohort."""


def raw_scan_problem(img: nib.Nifti1Image) -> str | None:
    """Why a raw scan cannot be preprocessed, or None if it can.

    Checked from the header alone, before any stage runs, so a scan that would come out
    as a plausible-looking but wrong volume fails with its reason instead
    (docs/data/cohort-definition.md, rule 4a).
    """
    if int(img.header["qform_code"]) == 0 and int(img.header["sform_code"]) == 0:
        # Both codes zero means the file carries no orientation claim at all, not
        # just an unusual one — nibabel's affine is then a guessed fallback, and no
        # registration can correct an input that never said which way is up.
        return "no orientation in header"
    shape = tuple(int(n) for n in img.shape)
    if len(shape) < 3 or any(n != 1 for n in shape[3:]):
        return f"not a 3D volume (shape {shape})"
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    if max(zooms) > MAX_RAW_VOXEL_MM:
        return f"voxel size {zooms} mm is coarser than {MAX_RAW_VOXEL_MM} mm"
    if min(shape[:3]) < MIN_RAW_EXTENT_VOXELS:
        return f"not a 3D volume (shape {shape})"
    return None


def _stage_orient(input_path: Path, output_path: Path) -> StageResult:
    try:
        img = load_nifti(input_path)
        problem = raw_scan_problem(img)
        if problem is not None:
            return StageResult(stage=Stage.ORIENT, succeeded=False, message=problem)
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
    """Run HD-BET 2.x.

    HD-BET 2.0.1 asserts that ``-o`` ends with ``.nii.gz``; a bare stem raises
    ``AssertionError`` before any volume is written. The stripped brain is written to
    that path; an optional ``*_bet.nii.gz`` mask may appear alongside.
    """
    if not str(output_path).endswith(".nii.gz"):
        return StageResult(
            stage=Stage.BRAIN_EXTRACT,
            succeeded=False,
            message="HD-BET 2.x requires -o to end with .nii.gz",
        )
    cmd = [
        "hd-bet",
        "-i",
        str(input_path),
        "-o",
        str(output_path),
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
    if not output_path.is_file():
        # Older HD-BET 1.x wrote ``<stem>_bet.nii.gz`` when ``-o`` was a stem.
        stem = output_path.with_suffix("").with_suffix("")
        legacy = stem.with_name(stem.name + "_bet.nii.gz")
        if legacy.is_file():
            shutil.copyfile(legacy, output_path)
        else:
            return StageResult(
                stage=Stage.BRAIN_EXTRACT,
                succeeded=False,
                message="hd-bet produced no output volume",
            )
    return StageResult(
        stage=Stage.BRAIN_EXTRACT,
        succeeded=True,
        output_path=output_path,
    )


def _run_otsu_strip(input_path: Path, output_path: Path) -> StageResult:
    try:
        img = load_nifti(input_path)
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
        log.warning("HD-BET failed or missing; allow_dev_skull_strip=True — using otsu strip")
    if config.allow_dev_skull_strip or config.brain_extraction == "otsu":
        return _run_otsu_strip(input_path, output_path)
    return StageResult(
        stage=Stage.BRAIN_EXTRACT,
        succeeded=False,
        message="brain extraction requires HD-BET (set allow_dev_skull_strip only in tests)",
    )


def _rigid_transform(
    fixed: sitk.Image,
    moving: sitk.Image,
    *,
    iterations: int,
) -> sitk.Transform:
    """Rigid transform from ``fixed`` space to ``moving`` space (SimpleITK convention).

    Euler3DTransform mixes two units in one parameter vector: three rotations in
    radians and three translations in millimetres. Left unscaled, the optimizer takes
    equal-sized steps in both, so a step sized for millimetre translation is a huge
    step in radians — one step of 1.0 rad is a 57 degree turn, enough to flip a head
    onto its side while every stage still reports success (found via a visually
    rotated real subject that visual QC caught and every automated stage check missed).
    ``SetOptimizerScalesFromPhysicalShift`` weights each parameter by how much physical
    displacement a unit change in it produces, so rotation and translation steps
    become comparable.
    """
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(32)
    reg.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-6, iterations)
    reg.SetInterpolator(sitk.sitkLinear)
    initial = sitk.CenteredTransformInitializer(
        fixed,
        moving,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.MOMENTS,
    )
    reg.SetInitialTransform(initial, inPlace=False)
    reg.SetOptimizerScalesFromPhysicalShift()
    return reg.Execute(fixed, moving)


def _stage_register(
    input_path: Path,
    output_path: Path,
    config: PreprocessingConfig,
    *,
    template_path: Path,
    within_subject_reference: SubjectReference | None,
    save_reference_to: SubjectReference | None,
) -> StageResult:
    """Rigidly register one N4-corrected (full-head) visit onto the template grid.

    Runs before HD-BET: BrainIAC's ``temp_head`` still has extracranial tissue, so
    stripped-brain → full-head matching is avoided. Every visit is resampled exactly
    once. A later visit under ``within_subject_then_template`` is resampled through
    the composite ``visit <- reference <- template``: SimpleITK applies the transform
    added last first, so the reference's template transform goes in last.
    """
    try:
        template = sitk.ReadImage(str(template_path), sitk.sitkFloat32)
        moving = sitk.ReadImage(str(input_path), sitk.sitkFloat32)
        transform: sitk.Transform
        if within_subject_reference is not None:
            if not within_subject_reference.exists():
                return StageResult(
                    stage=Stage.REGISTER,
                    succeeded=False,
                    message=f"subject reference missing: {within_subject_reference}",
                )
            reference = sitk.ReadImage(str(within_subject_reference.brain_path), sitk.sitkFloat32)
            to_visit = _rigid_transform(
                reference, moving, iterations=config.registration_iterations
            )
            composite = sitk.CompositeTransform(3)
            composite.AddTransform(to_visit)
            composite.AddTransform(sitk.ReadTransform(str(within_subject_reference.transform_path)))
            transform = composite
            message = "registered to subject reference, then to template"
        else:
            transform = _rigid_transform(
                template, moving, iterations=config.registration_iterations
            )
            message = "registered to template"
        resampled = sitk.Resample(
            moving, template, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32
        )
        sitk.WriteImage(resampled, str(output_path))
        if save_reference_to is not None:
            save_reference_to.brain_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(input_path, save_reference_to.brain_path)
            sitk.WriteTransform(transform, str(save_reference_to.transform_path))
            message += "; saved as subject reference"
        return StageResult(
            stage=Stage.REGISTER, succeeded=True, output_path=output_path, message=message
        )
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
        img = load_nifti(input_path)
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
        img = load_nifti(input_path)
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
