"""Tests for OASIS-3 FreeSurfer spreadsheet anatomy targets (#17)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from oasis_dl.preprocessing.freesurfer_table import (
    build_anatomy_sidecar,
    row_to_raw_targets,
)


def _spreadsheet_row() -> pd.Series:
    return pd.Series(
        {
            "MR_session": "OAS310001_MR_d0129",
            "FS QC Status": "Passed",
            "IntraCranialVol": 1500000.0,
            "Left-Hippocampus_volume": 4000.0,
            "Right-Hippocampus_volume": 4100.0,
            "Left-Lateral-Ventricle_volume": 12000.0,
            "Right-Lateral-Ventricle_volume": 13000.0,
            "Left-Inf-Lat-Vent_volume": 800.0,
            "Right-Inf-Lat-Vent_volume": 900.0,
            "3rd-Ventricle_volume": 1000.0,
            "4th-Ventricle_volume": 1100.0,
            "5th-Ventricle_volume": 50.0,
            "lh_entorhinal_volume": 1200.0,
            "rh_entorhinal_volume": 1300.0,
            "TotalGrayVol": 600000.0,
            "CSF_volume": 50000.0,
        }
    )


class TestSpreadsheetTargets:
    def test_row_maps_volumes(self) -> None:
        targets = row_to_raw_targets(_spreadsheet_row())
        assert targets["hippocampus_left_mm3"] == 4000.0
        assert (
            targets["total_ventricular_volume_mm3"] == 12000 + 13000 + 800 + 900 + 1000 + 1100 + 50
        )
        assert "csf_to_brain_ratio" in targets

    def test_build_sidecar_from_manifest(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        manifest = tmp_path / "manifest.csv"
        pd.DataFrame(
            [
                {
                    "subject_id": "OAS310001",
                    "session_id": "OAS310001_MR_d0129",
                    "partition": "train",
                    "days_from_entry": 129,
                    "scan_path": "/tmp/x.nii.gz",
                    "label": 0,
                    "is_target_visit": True,
                    "exclusion_reason": "",
                }
            ]
        ).to_csv(manifest, index=False)

        fs_path = tmp_path / "fs.csv"
        pd.DataFrame([_spreadsheet_row().to_dict()]).to_csv(fs_path, index=False)

        def fake_path(root: Path) -> Path:
            return fs_path

        monkeypatch.setattr(
            "oasis_dl.preprocessing.freesurfer_table.freesurfer_spreadsheet_path",
            fake_path,
        )
        out = tmp_path / "anatomy.json"
        summary = build_anatomy_sidecar(
            manifest_path=manifest,
            oasis_root=tmp_path,
            output_path=out,
        )
        assert summary["n_sessions_with_targets"] == 1
        assert out.is_file()

    def test_duplicate_spreadsheet_rows_for_a_session_stop_the_build(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Two rows for one session could be a FreeSurfer rerun; picking one silently
        # could pick the failed one, so the build must refuse instead.
        manifest = tmp_path / "manifest.csv"
        pd.DataFrame(
            [
                {
                    "subject_id": "OAS310001",
                    "session_id": "OAS310001_MR_d0129",
                    "partition": "train",
                    "days_from_entry": 129,
                    "scan_path": "/tmp/x.nii.gz",
                    "label": 0,
                    "is_target_visit": True,
                    "exclusion_reason": "",
                }
            ]
        ).to_csv(manifest, index=False)
        failed = {**_spreadsheet_row().to_dict(), "FS QC Status": "Failed"}
        fs_path = tmp_path / "fs.csv"
        pd.DataFrame([failed, _spreadsheet_row().to_dict()]).to_csv(fs_path, index=False)
        monkeypatch.setattr(
            "oasis_dl.preprocessing.freesurfer_table.freesurfer_spreadsheet_path",
            lambda root: fs_path,
        )

        with pytest.raises(ValueError, match="more than one row"):
            build_anatomy_sidecar(
                manifest_path=manifest,
                oasis_root=tmp_path,
                output_path=tmp_path / "anatomy.json",
            )
