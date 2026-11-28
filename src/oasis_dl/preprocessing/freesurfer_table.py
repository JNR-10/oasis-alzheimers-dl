"""OASIS-3 FreeSurfer spreadsheet reader (issue #17).

One row per MR session with volumetric columns. QC-failed or quarantined rows are
omitted; missing measures are never zero-filled.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from oasis_dl.preprocessing.anatomy import CANDIDATE_TARGETS, normalize_targets
from oasis_dl.types import Label, SessionId, Visit

_FREESURFER_CSV = (
    "OASIS3_data_files_full_set/scans/FS-Freesurfer_output/resources/csv/files/"
    "OASIS3_Freesurfer_output.csv"
)

_SPREADSHEET_TO_TARGET: dict[str, str] = {
    "Left-Hippocampus_volume": "hippocampus_left_mm3",
    "Right-Hippocampus_volume": "hippocampus_right_mm3",
    "Left-Lateral-Ventricle_volume": "lateral_ventricle_left_mm3",
    "Right-Lateral-Ventricle_volume": "lateral_ventricle_right_mm3",
    "lh_entorhinal_volume": "entorhinal_left_mm3",
    "rh_entorhinal_volume": "entorhinal_right_mm3",
    "TotalGrayVol": "total_gray_matter_mm3",
}

_VENTRICLE_PARTS = (
    "Left-Lateral-Ventricle_volume",
    "Right-Lateral-Ventricle_volume",
    "Left-Inf-Lat-Vent_volume",
    "Right-Inf-Lat-Vent_volume",
    "3rd-Ventricle_volume",
    "4th-Ventricle_volume",
    "5th-Ventricle_volume",
)

_PASS_STATUS = frozenset({"passed", "pass", "pass with edits"})


def freesurfer_spreadsheet_path(oasis_root: Path) -> Path:
    return oasis_root / _FREESURFER_CSV


def load_freesurfer_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"FreeSurfer spreadsheet not found: {path}")
    return pd.read_csv(path)


def _qc_passed(status: object) -> bool:
    if status is None or (isinstance(status, float) and pd.isna(status)):
        return False
    text = str(status).strip().lower()
    return any(text.startswith(s) for s in _PASS_STATUS)


def row_to_raw_targets(row: pd.Series) -> dict[str, float]:
    """Map one spreadsheet row to candidate targets (mm³), omitting missing fields."""
    built: dict[str, float] = {}
    for column, name in _SPREADSHEET_TO_TARGET.items():
        if column not in row.index or pd.isna(row[column]):
            continue
        value = float(row[column])
        if value <= 0:
            continue
        built[name] = value

    parts: list[float] = []
    for column in _VENTRICLE_PARTS:
        if column not in row.index or pd.isna(row[column]):
            parts = []
            break
        parts.append(float(row[column]))
    if parts:
        built["total_ventricular_volume_mm3"] = float(sum(parts))

    if (
        "CSF_volume" in row.index
        and "TotalGrayVol" in row.index
        and not pd.isna(row["CSF_volume"])
        and not pd.isna(row["TotalGrayVol"])
    ):
        gray = float(row["TotalGrayVol"])
        csf = float(row["CSF_volume"])
        if gray > 0 and csf > 0:
            built["csf_to_brain_ratio"] = csf / gray

    return {k: v for k, v in built.items() if k in CANDIDATE_TARGETS}


def etiv_from_row(row: pd.Series) -> float | None:
    if "IntraCranialVol" not in row.index or pd.isna(row["IntraCranialVol"]):
        return None
    value = float(row["IntraCranialVol"])
    return value if value > 0 else None


def build_anatomy_sidecar(
    *,
    manifest_path: Path,
    oasis_root: Path,
    output_path: Path,
    partitions: frozenset[str] = frozenset({"train"}),
) -> dict[str, object]:
    """Join FreeSurfer spreadsheet rows to in-sample training sessions.

    Writes a JSON sidecar under ``OASIS_ROOT`` and returns a summary dict with counts
    and the direction sanity check (group means only, no subject identifiers).
    """
    from oasis_dl.data.manifest import read_manifest

    manifest = read_manifest(manifest_path)
    table = load_freesurfer_table(freesurfer_spreadsheet_path(oasis_root))
    table = table.set_index("MR_session", drop=False)

    targets_by_session: dict[str, dict[str, float]] = {}
    skipped_qc = 0
    skipped_missing = 0

    for record in manifest.to_dict(orient="records"):
        if str(record.get("exclusion_reason", "")) == "sampled_out":
            continue
        partition = str(record.get("partition", "") or "")
        if partition not in partitions:
            continue
        session_id = str(record["session_id"])
        if session_id not in table.index:
            skipped_missing += 1
            continue
        row = table.loc[session_id]
        # One spreadsheet row per MR_session is the contract. Two rows could be a
        # FreeSurfer rerun, and picking one silently could pick the failed run.
        if isinstance(row, pd.DataFrame):
            raise ValueError(
                f"FreeSurfer spreadsheet has more than one row ({len(row)}) for a sampled "
                "session; resolve the duplicates before building targets"
            )
        if not _qc_passed(row.get("FS QC Status")):
            skipped_qc += 1
            continue
        raw = row_to_raw_targets(row)
        if not raw:
            skipped_missing += 1
            continue
        etiv = etiv_from_row(row)
        if etiv is None:
            skipped_missing += 1
            continue
        targets_by_session[session_id] = normalize_targets(raw, etiv_mm3=etiv)

    sanity = _direction_sanity_check(manifest, targets_by_session)

    payload = {
        "partitions": sorted(partitions),
        "n_sessions_with_targets": len(targets_by_session),
        "skipped_qc": skipped_qc,
        "skipped_missing_or_incomplete": skipped_missing,
        "sanity_check": sanity,
        "targets_by_session": targets_by_session,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {
        "n_sessions_with_targets": len(targets_by_session),
        "skipped_qc": skipped_qc,
        "skipped_missing_or_incomplete": skipped_missing,
        "sanity_check": sanity,
        "output_path": str(output_path),
    }


def _direction_sanity_check(
    manifest: pd.DataFrame,
    targets_by_session: dict[str, dict[str, float]],
) -> dict[str, object]:
    """Hippocampus lower / ventricles higher in impaired subjects (group means only)."""
    impaired: list[tuple[float, float]] = []
    normal: list[tuple[float, float]] = []

    for record in manifest.to_dict(orient="records"):
        if str(record.get("exclusion_reason", "")) == "sampled_out":
            continue
        if not record.get("is_target_visit"):
            continue
        session_id = str(record["session_id"])
        if session_id not in targets_by_session:
            continue
        label = record.get("label", "")
        if label == "" or pd.isna(label):
            continue
        tgt = targets_by_session[session_id]
        hippo = None
        if "hippocampus_left_mm3" in tgt and "hippocampus_right_mm3" in tgt:
            hippo = (tgt["hippocampus_left_mm3"] + tgt["hippocampus_right_mm3"]) / 2.0
        vent = tgt.get("total_ventricular_volume_mm3")
        if hippo is None or vent is None:
            continue
        bucket = impaired if int(float(label)) == int(Label.IMPAIRED) else normal
        bucket.append((hippo, vent))

    def means(bucket: list[tuple[float, float]]) -> dict[str, float] | None:
        if not bucket:
            return None
        hippos, vents = zip(*bucket, strict=True)
        return {
            "mean_eTIV_normalized_hippocampus": float(sum(hippos) / len(hippos)),
            "mean_eTIV_normalized_ventricles": float(sum(vents) / len(vents)),
            "n_visits": len(bucket),
        }

    impaired_means = means(impaired)
    normal_means = means(normal)
    directions_ok: bool | None = None
    if impaired_means and normal_means:
        directions_ok = (
            impaired_means["mean_eTIV_normalized_hippocampus"]
            < normal_means["mean_eTIV_normalized_hippocampus"]
            and impaired_means["mean_eTIV_normalized_ventricles"]
            > normal_means["mean_eTIV_normalized_ventricles"]
        )

    return {
        "impaired_target_visits": impaired_means,
        "cognitively_normal_target_visits": normal_means,
        "directions_match_predecessor_trend": directions_ok,
    }


def load_anatomy_sidecar(path: Path) -> dict[SessionId, dict[str, float]]:
    """Read a sidecar produced by :func:`build_anatomy_sidecar`."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw = payload.get("targets_by_session", {})
    return {
        SessionId(key): {str(k): float(v) for k, v in value.items()} for key, value in raw.items()
    }


def attach_anatomy_to_visits(
    visits: list[Visit],
    sidecar: dict[SessionId, dict[str, float]],
) -> list[Visit]:
    """Return new :class:`~oasis_dl.types.Visit` objects with ``anatomy_targets`` set."""
    from dataclasses import replace

    out = []
    for visit in visits:
        targets = sidecar.get(visit.session_id)
        out.append(replace(visit, anatomy_targets=targets if targets else visit.anatomy_targets))
    return out
