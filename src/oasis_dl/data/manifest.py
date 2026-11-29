"""The cohort manifest — the single source of truth for what was trained on.

A manifest pins the cohort: which subjects, which visits, which partition, which label,
under which seed. Results are reproducible only to the extent that the manifest that
produced them is recoverable, so manifests are written once and treated as immutable
(ADR-0008) — writing over an existing path is an error, not an overwrite.

Manifests carry subject identifiers and therefore never enter version control. They
live under ``data/manifests/``, which is gitignored.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Final

import pandas as pd

from oasis_dl.utils.files import atomic_copy

COLUMNS: Final[tuple[str, ...]] = (
    "subject_id",
    "session_id",
    "partition",
    "days_from_entry",
    "scan_path",
    "label",
    "is_target_visit",
    "exclusion_reason",
)
"""The manifest schema.

``exclusion_reason`` is non-empty for sessions that did not become visits. Excluded
sessions stay in the file rather than being dropped, because the count of what was
removed and why is part of the cohort definition
(``docs/data/cohort-definition.md``) and cannot be recovered once discarded.

Sessions dropped by the ADR-0010 subject sample carry their own reason, distinct from
a preprocessing failure. They were never preprocessed, and recording them as failures
would make the pipeline look broken on scans it never opened.
"""


def _missing_columns(frame: pd.DataFrame) -> list[str]:
    return [name for name in COLUMNS if name not in frame.columns]


def write_manifest(frame: pd.DataFrame, path: Path) -> None:
    """Write a manifest, refusing to overwrite an existing one.

    Overwriting is refused because a manifest is the record of a run that may already
    have produced results. A new cohort means a new filename, which keeps the old
    results interpretable.

    Raises:
        FileExistsError: If ``path`` already exists.
        ValueError: If any of :data:`COLUMNS` is missing.
    """
    missing = _missing_columns(frame)
    if missing:
        raise ValueError(f"manifest is missing columns: {', '.join(missing)}")
    if path.exists():
        raise FileExistsError(
            f"refusing to overwrite existing manifest at {path}; "
            f"a new cohort needs a new filename (ADR-0008)"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    # Column order is part of the schema contract — write in COLUMNS order even if the
    # caller built the frame with extras or a different order.
    frame.loc[:, list(COLUMNS)].to_csv(path, index=False)


def patch_manifest_rows(
    path: Path,
    updates: dict[str, dict[str, str]],
    *,
    backup: bool = True,
) -> None:
    """Update in-place rows keyed by ``session_id`` (preprocessing outcomes).

    The cohort manifest under ``OASIS_ROOT`` may be amended after preprocessing to
    record ``exclusion_reason`` and the final ``scan_path``. With ``backup``, the first
    patch copies the manifest to ``<name>.bak`` byte for byte, and later patches never
    overwrite that copy, so the manifest as frozen by ``build_cohort`` survives any
    number of preprocessing runs.

    Raises:
        KeyError: If an update names a column that is not in the manifest schema.
    """
    frame = read_manifest(path)
    backup_path = path.with_suffix(path.suffix + ".bak")
    if backup and not backup_path.exists():
        atomic_copy(path, backup_path)
    for session_id, patch in updates.items():
        mask = frame["session_id"].astype(str) == str(session_id)
        if not mask.any():
            continue
        for key, value in patch.items():
            if key not in frame.columns:
                raise KeyError(f"{key!r} is not a manifest column")
            # An all-empty column reads back as float; a string must still fit.
            frame[key] = frame[key].astype(object)
            frame.loc[mask, key] = value
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            frame.loc[:, list(COLUMNS)].to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_manifest(path: Path) -> pd.DataFrame:
    """Read a manifest and validate its schema.

    Raises:
        FileNotFoundError: If the manifest is absent.
        ValueError: If any of :data:`COLUMNS` is missing.
    """
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path}")
    frame = pd.read_csv(path)
    missing = _missing_columns(frame)
    if missing:
        raise ValueError(f"manifest is missing columns: {', '.join(missing)}")
    return frame.loc[:, list(COLUMNS)]
