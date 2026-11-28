"""Reconstruct :class:`~oasis_dl.types.Visit` rows from the frozen manifest."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from oasis_dl.data.manifest import read_manifest
from oasis_dl.preprocessing.freesurfer_table import attach_anatomy_to_visits, load_anatomy_sidecar
from oasis_dl.types import Label, SessionId, SubjectId, Visit


def visits_from_manifest(
    manifest_path: Path,
    *,
    anatomy_sidecar_path: Path | None = None,
    in_sample_only: bool = True,
) -> list[Visit]:
    """Build visits for training/evaluation loaders from a local manifest.

    Args:
        manifest_path: Cohort manifest under ``OASIS_ROOT``.
        anatomy_sidecar_path: Optional JSON sidecar from :mod:`oasis_dl.cli.build_anatomy`.
        in_sample_only: Drop ``sampled_out`` rows when true.
    """
    frame = read_manifest(manifest_path)
    visits: list[Visit] = []
    for record in frame.to_dict(orient="records"):
        reason = str(record.get("exclusion_reason", "") or "")
        if in_sample_only and reason == "sampled_out":
            continue
        if reason.startswith(("preprocessing_failed", "preprocessing_skipped")):
            continue
        raw_label = record.get("label", "")
        label = None
        if raw_label != "" and not pd.isna(raw_label):
            label = Label(int(float(raw_label)))
        visits.append(
            Visit(
                subject_id=SubjectId(str(record["subject_id"])),
                session_id=SessionId(str(record["session_id"])),
                days_from_entry=int(record["days_from_entry"]),
                scan_path=Path(str(record["scan_path"])),
                label=label,
            )
        )
    if anatomy_sidecar_path is not None and anatomy_sidecar_path.is_file():
        sidecar = load_anatomy_sidecar(anatomy_sidecar_path)
        return attach_anatomy_to_visits(visits, sidecar)
    return visits
