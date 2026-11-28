"""Empirical comparison for #16: template-only vs within-subject-then-template.

The measure is how different a subject's earliest and latest visits still look after
registration: the mean absolute voxel difference between the two preprocessed volumes.
Rigid registration cannot remove atrophy, so what this difference mostly measures is
residual misalignment. **Lower is better**: the visits line up more closely, and the
change that remains is closer to real change.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from oasis_dl.preprocessing.pipeline import (
    PreprocessingConfig,
    SubjectReference,
    load_nifti,
    preprocess_session,
)


@dataclass(frozen=True)
class RegistrationComparison:
    subject_id: str
    n_visits_on_disk: int
    mean_absolute_diff_template: float | None
    mean_absolute_diff_within_subject: float | None


def _longitudinal_mae(paths: list[Path]) -> float | None:
    """Mean absolute voxel difference between earliest and latest preprocessed visits.

    Paths sort by name, which is chronological because session labels zero-pad the day.
    """
    if len(paths) < 2:
        return None
    ordered = sorted(paths, key=lambda p: p.name)
    early = load_nifti(ordered[0]).get_fdata(dtype=np.float32)
    late = load_nifti(ordered[-1]).get_fdata(dtype=np.float32)
    mask = (early != 0) & (late != 0)
    if not mask.any():
        return None
    return float(np.mean(np.abs(early[mask] - late[mask])))


_SESSION_DAY = re.compile(r"_d(\d+)$")


def _session_day(path: Path) -> int:
    session = path.parent.parent.name if path.parent.name.startswith("anat") else path.stem
    match = _SESSION_DAY.search(session)
    return int(match.group(1)) if match else 0


def compare_registration_strategies(
    *,
    subject_id: str,
    raw_scan_paths: list[Path],
    output_dir: Path,
    config: PreprocessingConfig,
) -> RegistrationComparison:
    """Run both registration arms on one subject's on-disk visits.

    The within-subject arm works exactly as preprocessing does: the first visit that
    succeeds becomes the subject reference and every later visit is aligned to it.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    template_paths: list[Path] = []
    within_paths: list[Path] = []
    sorted_scans = sorted(raw_scan_paths, key=_session_day)
    reference = SubjectReference.in_directory(output_dir / "_reference")
    have_reference = False
    for scan in sorted_scans:
        session = scan.parent.parent.name if scan.parent.name.startswith("anat") else scan.stem
        tpl_out = output_dir / f"{session}_template.nii.gz"
        within_out = output_dir / f"{session}_within.nii.gz"

        tpl_cfg = PreprocessingConfig(
            volume_shape=config.volume_shape,
            template_path=config.template_path,
            registration_target="template",
            allow_dev_skull_strip=config.allow_dev_skull_strip,
            registration_iterations=config.registration_iterations,
        )
        within_cfg = PreprocessingConfig(
            volume_shape=config.volume_shape,
            template_path=config.template_path,
            registration_target="within_subject_then_template",
            allow_dev_skull_strip=config.allow_dev_skull_strip,
            registration_iterations=config.registration_iterations,
        )

        tpl_results = preprocess_session(scan, tpl_out, tpl_cfg)
        if not tpl_results or not tpl_results[-1].succeeded:
            continue

        within_results = preprocess_session(
            scan,
            within_out,
            within_cfg,
            within_subject_reference=reference if have_reference else None,
            save_reference_to=None if have_reference else reference,
        )
        if within_results and within_results[-1].succeeded:
            # Both arms are scored on the same visits, or the comparison is unfair.
            template_paths.append(tpl_out)
            within_paths.append(within_out)
            have_reference = True

    return RegistrationComparison(
        subject_id=subject_id,
        n_visits_on_disk=len(sorted_scans),
        mean_absolute_diff_template=_longitudinal_mae(template_paths),
        mean_absolute_diff_within_subject=_longitudinal_mae(within_paths),
    )
