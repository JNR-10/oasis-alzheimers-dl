"""Compare registration strategies for #16 / ADR-0012."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import hydra
from omegaconf import DictConfig

from oasis_dl.cli import CONFIG_PATH
from oasis_dl.preprocessing.pipeline import (
    PreprocessingConfig,
    effective_voxel_size_mm,
    resolve_template_path,
)
from oasis_dl.preprocessing.registration_study import compare_registration_strategies

log = logging.getLogger(__name__)

_MULTI_VISIT_SUBJECTS = ("OAS30013", "OAS30072", "OAS30073", "OAS30080")


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="config")
def main(cfg: DictConfig) -> None:
    oasis_root = Path(os.environ.get("OASIS_ROOT", ""))
    if not oasis_root.is_dir():
        raise RuntimeError("OASIS_ROOT is not set or not a directory")

    allow_dev = os.environ.get("OASIS_ALLOW_DEV_SKULL_STRIP", "0") == "1"
    template = resolve_template_path(PreprocessingConfig())
    pre_cfg = PreprocessingConfig(
        volume_shape=tuple(int(x) for x in cfg.data.volume_shape),
        template_path=template,
        allow_dev_skull_strip=allow_dev,
        registration_iterations=40,
    )
    out_root = oasis_root / "manifests" / "registration_study"
    results = []
    for subject in _MULTI_VISIT_SUBJECTS:
        hits = sorted(
            (oasis_root / "oasis3_download" / "scans").glob(f"{subject}_MR_d*/*/*T1w.nii.gz")
        )
        by_session: dict[str, list[Path]] = {}
        for path in hits:
            session = path.parent.parent.name
            by_session.setdefault(session, []).append(path)
        scans = [sorted(paths)[0] for paths in by_session.values()]
        comparison = compare_registration_strategies(
            subject_id=subject,
            raw_scan_paths=scans,
            output_dir=out_root / subject,
            config=pre_cfg,
        )
        results.append(comparison)
        log.info("%s: %s", subject, comparison)

    tpl_scores = [r.mean_absolute_diff_template for r in results if r.mean_absolute_diff_template]
    within_scores = [
        r.mean_absolute_diff_within_subject for r in results if r.mean_absolute_diff_within_subject
    ]
    mean_tpl = sum(tpl_scores) / len(tpl_scores) if tpl_scores else None
    mean_within = sum(within_scores) / len(within_scores) if within_scores else None
    default = "within_subject_then_template"
    if mean_tpl is not None and mean_within is not None:
        if mean_within <= mean_tpl * 1.01 or mean_tpl > mean_within:
            default = "within_subject_then_template"
        else:
            default = "template"

    report = {
        "subjects": [r.__dict__ for r in results],
        "mean_longitudinal_mae_template": mean_tpl,
        "mean_longitudinal_mae_within_subject": mean_within,
        "recommended_default": default,
        "voxel_size_mm_measured": effective_voxel_size_mm(template, pre_cfg.volume_shape),
        "hd_bet_used": not allow_dev,
    }
    report_path = out_root / "registration_comparison.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log.info("wrote %s", report_path)
    log.info("recommended default: %s", default)


if __name__ == "__main__":
    main()
