"""Compare registration strategies for #16 / ADR-0012.

The subjects to compare are listed one per line in
``${OASIS_ROOT}/manifests/registration_study/subjects.txt``, a local file, so that no
subject identifier enters git. Choose them from the train partition only, so the
choice of registration never looks at validation or test subjects.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import hydra
from omegaconf import DictConfig

from oasis_dl.cli import CONFIG_PATH
from oasis_dl.data.oasis3 import raw_t1w_path
from oasis_dl.preprocessing.checkpoints import checkpointing_enabled
from oasis_dl.preprocessing.pipeline import (
    PreprocessingConfig,
    effective_voxel_size_mm,
    resolve_template_path,
)
from oasis_dl.preprocessing.registration_study import compare_registration_strategies

log = logging.getLogger(__name__)


def _read_subjects(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(
            f"no subject list at {path}; write one train-partition subject id per line"
        )
    subjects = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [s for s in subjects if s and not s.startswith("#")]


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="config")
def main(cfg: DictConfig) -> None:
    oasis_root = Path(os.environ.get("OASIS_ROOT", ""))
    if not oasis_root.is_dir():
        raise RuntimeError("OASIS_ROOT is not set or not a directory")

    allow_dev = os.environ.get("OASIS_ALLOW_DEV_SKULL_STRIP", "0") == "1"
    template = resolve_template_path(PreprocessingConfig())
    x, y, z = (int(v) for v in cfg.data.volume_shape)
    pre_cfg = PreprocessingConfig(
        volume_shape=(x, y, z),
        template_path=template,
        allow_dev_skull_strip=allow_dev,
        registration_iterations=40,
    )
    out_root = oasis_root / "manifests" / "registration_study"
    use_checkpoints = checkpointing_enabled()
    log.info("stage checkpoints enabled: %s", use_checkpoints)
    results = []
    for subject in _read_subjects(out_root / "subjects.txt"):
        session_dirs = sorted((oasis_root / "oasis3_download" / "scans").glob(f"{subject}_MR_d*"))
        scans = [
            scan
            for scan in (raw_t1w_path(oasis_root, d.name) for d in session_dirs)
            if scan is not None
        ]
        comparison = compare_registration_strategies(
            subject_id=subject,
            raw_scan_paths=scans,
            output_dir=out_root / subject,
            config=pre_cfg,
            checkpoint_dir=out_root / "_checkpoints" / subject if use_checkpoints else None,
        )
        results.append(comparison)
        log.info("%s: %s", subject, comparison)

    tpl_scores = [
        r.mean_absolute_diff_template for r in results if r.mean_absolute_diff_template is not None
    ]
    within_scores = [
        r.mean_absolute_diff_within_subject
        for r in results
        if r.mean_absolute_diff_within_subject is not None
    ]
    mean_tpl = sum(tpl_scores) / len(tpl_scores) if tpl_scores else None
    mean_within = sum(within_scores) / len(within_scores) if within_scores else None
    # Lower is better (residual misalignment). A tie or a near-tie keeps the
    # pre-registered within-subject default.
    default: str | None = None
    if mean_tpl is not None and mean_within is not None:
        default = "within_subject_then_template" if mean_within <= mean_tpl * 1.01 else "template"

    report = {
        "subjects": [r.__dict__ for r in results],
        "mean_longitudinal_mae_template": mean_tpl,
        "mean_longitudinal_mae_within_subject": mean_within,
        "recommended_default": default,
        "voxel_size_mm_measured": effective_voxel_size_mm(template, pre_cfg.volume_shape),
        "dev_skull_strip_allowed": allow_dev,
    }
    report_path = out_root / "registration_comparison.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log.info("wrote %s", report_path)
    log.info("recommended default: %s", default)


if __name__ == "__main__":
    main()
