"""Export the frozen ADR-0010 sample inventory for download planning (#1, #15).

Outputs live under ``OASIS_ROOT`` only. Subject and session identifiers stay out of
git; this module writes them locally so Niru's download list can be scoped to the
300-subject sample rather than the full OASIS-3 inventory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from oasis_dl.data.manifest import read_manifest


@dataclass(frozen=True)
class SampleInventoryCounts:
    """Aggregate counts safe to post on GitHub (no subject/session identifiers)."""

    sampled_subjects: int
    in_sample_sessions: int
    sampled_out_sessions: int
    raw_t1_on_disk: int
    raw_t1_missing: int
    preprocessed_on_disk: int


def _raw_scan_exists(oasis_root: Path, session_id: str) -> bool:
    raw_dir = oasis_root / "oasis3_download" / "scans" / session_id
    if not raw_dir.exists():
        return False
    return any(raw_dir.rglob("*T1w.nii.gz"))


def export_sample_inventory(
    *,
    oasis_root: Path,
    manifest_path: Path,
    output_dir: Path | None = None,
) -> tuple[Path, Path, SampleInventoryCounts]:
    """Write the in-sample session list and a counts summary under ``OASIS_ROOT``.

    Returns:
        Paths to ``sampled_sessions.csv`` and ``sample_inventory.json``, and the
        aggregate counts (for issue comments).
    """
    output_dir = output_dir or (oasis_root / "manifests")
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(manifest_path)

    rows: list[dict[str, object]] = []
    raw_on_disk = 0
    preproc_on_disk = 0

    for record in manifest.to_dict(orient="records"):
        reason = str(record.get("exclusion_reason", "") or "")
        if reason == "sampled_out":
            continue
        session_id = str(record["session_id"])
        scan_path = Path(str(record["scan_path"]))
        raw_present = _raw_scan_exists(oasis_root, session_id)
        if raw_present:
            raw_on_disk += 1
        preproc_present = scan_path.exists() and "preprocessed" in scan_path.parts
        if preproc_present:
            preproc_on_disk += 1
        rows.append(
            {
                "subject_id": record["subject_id"],
                "session_id": session_id,
                "partition": record.get("partition", ""),
                "raw_t1_on_disk": raw_present,
                "preprocessed_on_disk": preproc_present,
            }
        )

    session_path = output_dir / "sampled_sessions.csv"
    pd.DataFrame(rows).to_csv(session_path, index=False)

    in_sample = len(rows)
    sampled_subjects = len({r["subject_id"] for r in rows})
    sampled_out = int((manifest["exclusion_reason"] == "sampled_out").sum())
    counts = SampleInventoryCounts(
        sampled_subjects=sampled_subjects,
        in_sample_sessions=in_sample,
        sampled_out_sessions=sampled_out,
        raw_t1_on_disk=raw_on_disk,
        raw_t1_missing=in_sample - raw_on_disk,
        preprocessed_on_disk=preproc_on_disk,
    )
    summary_path = output_dir / "sample_inventory.json"
    summary_path.write_text(
        json.dumps(
            {
                "sampled_subjects": counts.sampled_subjects,
                "in_sample_sessions": counts.in_sample_sessions,
                "sampled_out_sessions": counts.sampled_out_sessions,
                "raw_t1_on_disk": counts.raw_t1_on_disk,
                "raw_t1_missing": counts.raw_t1_missing,
                "preprocessed_on_disk": counts.preprocessed_on_disk,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return session_path, summary_path, counts
