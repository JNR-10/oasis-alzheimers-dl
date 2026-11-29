"""Run MRI preprocessing over the cohort.

``make preprocess``

Failures are recorded in the manifest, not dropped — the count of what preprocessing
removed is part of the cohort definition (docs/data/cohort-definition.md). A session
with no raw scan on disk is recorded as skipped, never left looking preprocessed.

Under ``within_subject_then_template`` (ADR-0012) each subject's first visit that
preprocesses successfully becomes the subject reference, saved under
``preprocessed/<subject>/_reference/``, and every later visit is aligned to it.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Hashable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf

from oasis_dl import __version__ as package_version
from oasis_dl.cli import CONFIG_PATH
from oasis_dl.data.manifest import patch_manifest_rows, read_manifest
from oasis_dl.data.oasis3 import raw_t1w_path
from oasis_dl.preprocessing.checkpoints import checkpointing_enabled
from oasis_dl.preprocessing.pipeline import (
    PIPELINE_VERSION,
    PreprocessingConfig,
    StageResult,
    SubjectReference,
    effective_voxel_size_mm,
    preprocess_session,
    resolve_template_path,
)
from oasis_dl.preprocessing.qc import select_qc_sessions, write_orthographic_montage

log = logging.getLogger(__name__)


def _yaml_voxel_size(cfg: DictConfig) -> tuple[float, float, float] | None:
    raw = cfg.data.voxel_size_mm
    if OmegaConf.is_missing(cfg.data, "voxel_size_mm") or raw == "_tbd_":
        return None
    x, y, z = (float(v) for v in raw)
    return (x, y, z)


def _volume_shape(cfg: DictConfig) -> tuple[int, int, int]:
    x, y, z = (int(v) for v in cfg.data.volume_shape)
    return (x, y, z)


def _preprocessed_output(oasis_root: Path, subject_id: str, session_id: str) -> Path:
    return oasis_root / "preprocessed" / subject_id / f"{session_id}.nii.gz"


def _stage_payload(results: list[StageResult]) -> list[dict[str, object]]:
    return [
        {
            "stage": r.stage.value,
            "succeeded": r.succeeded,
            "message": r.message,
            "output_path": str(r.output_path) if r.output_path else None,
        }
        for r in results
    ]


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="config")
def main(cfg: DictConfig) -> None:
    """Preprocess in-sample sessions whose raw T1w is on disk; patch the manifest."""
    oasis_root = os.environ.get("OASIS_ROOT")
    if not oasis_root:
        raise RuntimeError("OASIS_ROOT is not set")
    root = Path(oasis_root)
    manifest_path = Path(cfg.data.manifest_path)

    allow_dev = os.environ.get("OASIS_ALLOW_DEV_SKULL_STRIP", "0") == "1"
    if allow_dev:
        log.warning(
            "OASIS_ALLOW_DEV_SKULL_STRIP=1 — using Otsu fallback when HD-BET is absent. "
            "Production #15 must unset this and use HD-BET."
        )
    template = resolve_template_path(PreprocessingConfig())
    voxel_size = _yaml_voxel_size(cfg) or effective_voxel_size_mm(template, _volume_shape(cfg))
    log.info("effective voxel_size_mm: %s", voxel_size)
    log.info("pipeline_version: %s (package %s)", PIPELINE_VERSION, package_version)

    pre_cfg = PreprocessingConfig(
        volume_shape=_volume_shape(cfg),
        voxel_size_mm=voxel_size,
        registration_target=str(cfg.data.registration_target),
        template_path=template,
        allow_dev_skull_strip=allow_dev,
    )
    use_checkpoints = checkpointing_enabled()
    log.info("stage checkpoints enabled: %s", use_checkpoints)

    manifest = read_manifest(manifest_path)
    run_dir = (
        root
        / "manifests"
        / "preprocess_runs"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    stage_log_path = run_dir / "stage_results.jsonl"
    summary_path = run_dir / "summary.json"

    by_subject: dict[str, list[dict[Hashable, Any]]] = {}
    for record in manifest.to_dict(orient="records"):
        if str(record.get("exclusion_reason", "")) == "sampled_out":
            continue
        sid = str(record["subject_id"])
        by_subject.setdefault(sid, []).append(record)

    succeeded_sessions: list[str] = []
    failed_sessions: list[str] = []
    outputs_by_session: dict[str, Path] = {}
    processed = failed = skipped = 0

    with stage_log_path.open("w", encoding="utf-8") as stage_log:
        for subject_id, rows in sorted(by_subject.items()):
            rows_sorted = sorted(rows, key=lambda r: int(r["days_from_entry"]))
            within_subject = pre_cfg.registration_target == "within_subject_then_template"
            reference = SubjectReference.in_directory(
                root / "preprocessed" / subject_id / "_reference"
            )
            have_reference = False
            for record in rows_sorted:
                session_id = str(record["session_id"])
                raw = raw_t1w_path(root, session_id)
                if raw is None:
                    skipped += 1
                    patch_manifest_rows(
                        manifest_path,
                        {session_id: {"exclusion_reason": "preprocessing_skipped:no_raw_scan"}},
                    )
                    continue
                out = _preprocessed_output(root, subject_id, session_id)
                results = preprocess_session(
                    raw,
                    out,
                    pre_cfg,
                    within_subject_reference=reference
                    if within_subject and have_reference
                    else None,
                    save_reference_to=reference if within_subject and not have_reference else None,
                    checkpoint_dir=root / "preprocessed" / subject_id / "_checkpoints" / session_id
                    if use_checkpoints
                    else None,
                )
                stage_log.write(
                    json.dumps(
                        {
                            "session_id": session_id,
                            "subject_id": subject_id,
                            "pipeline_version": PIPELINE_VERSION,
                            "stages": _stage_payload(results),
                        }
                    )
                    + "\n"
                )
                if not results or not results[-1].succeeded:
                    failed += 1
                    failed_sessions.append(session_id)
                    failed_stage = next(
                        (r for r in results if not r.succeeded),
                        results[0] if results else None,
                    )
                    message = failed_stage.message if failed_stage else "unknown failure"
                    patch_manifest_rows(
                        manifest_path,
                        {
                            session_id: {
                                "exclusion_reason": (
                                    f"preprocessing_failed:"
                                    f"{failed_stage.stage.value if failed_stage else 'unknown'}"
                                ),
                                "scan_path": str(record["scan_path"]),
                            }
                        },
                    )
                    log.warning("preprocess failed %s: %s", session_id, message)
                    continue
                processed += 1
                succeeded_sessions.append(session_id)
                outputs_by_session[session_id] = out
                patch_manifest_rows(
                    manifest_path, {session_id: {"exclusion_reason": "", "scan_path": str(out)}}
                )
                have_reference = True

    qc_dir = run_dir / "qc_montages"
    qc_sessions = select_qc_sessions(
        succeeded_sessions,
        failures=failed_sessions,
        sample_size=20,
    )
    for session_id in qc_sessions:
        volume = outputs_by_session.get(session_id)
        if volume is None or not volume.is_file():
            continue
        write_orthographic_montage(
            volume,
            qc_dir / f"{session_id}.png",
            title=f"{session_id} ({PIPELINE_VERSION})",
        )

    summary = {
        "pipeline_version": PIPELINE_VERSION,
        "package_version": package_version,
        "voxel_size_mm": list(voxel_size),
        "registration_target": pre_cfg.registration_target,
        "allow_dev_skull_strip": allow_dev,
        "n_succeeded": processed,
        "n_failed": failed,
        "n_skipped_no_raw": skipped,
        "qc_montage_sessions": qc_sessions,
        "stage_log": str(stage_log_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    log.info(
        "preprocess complete: %d succeeded, %d failed, %d skipped (no raw on disk); run dir %s",
        processed,
        failed,
        skipped,
        run_dir,
    )


if __name__ == "__main__":
    main()
