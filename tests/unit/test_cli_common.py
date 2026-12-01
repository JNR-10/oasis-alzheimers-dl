from pathlib import Path

import pandas as pd

from oasis_dl.cli._common import partition_assignment
from oasis_dl.types import Partition, SubjectId


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


class TestPartitionAssignment:
    def test_skips_sampled_out_rows_with_a_blank_partition(self, tmp_path: Path) -> None:
        """A sampled-out row's partition is blank in the CSV, read back by pandas as
        NaN rather than an empty string. Regression: `str(float("nan"))` is the
        non-empty string "nan", which used to reach `Partition("nan")` and raise."""
        manifest = tmp_path / "manifest.csv"
        _write_manifest(
            manifest,
            [
                {
                    "subject_id": "OAS1",
                    "session_id": "OAS1_MR_d0001",
                    "partition": "train",
                    "days_from_entry": 1,
                    "scan_path": "x",
                    "label": "",
                    "is_target_visit": True,
                    "exclusion_reason": "",
                },
                {
                    "subject_id": "OAS2",
                    "session_id": "OAS2_MR_d0001",
                    "partition": "",
                    "days_from_entry": 1,
                    "scan_path": "x",
                    "label": "",
                    "is_target_visit": False,
                    "exclusion_reason": "sampled_out",
                },
            ],
        )
        assignment = partition_assignment(manifest)
        assert assignment == {SubjectId("OAS1"): Partition.TRAIN}

    def test_skips_a_whitespace_only_partition(self, tmp_path: Path) -> None:
        manifest = tmp_path / "manifest.csv"
        _write_manifest(
            manifest,
            [
                {
                    "subject_id": "OAS1",
                    "session_id": "OAS1_MR_d0001",
                    "partition": "test",
                    "days_from_entry": 1,
                    "scan_path": "x",
                    "label": 1,
                    "is_target_visit": True,
                    "exclusion_reason": "",
                },
                {
                    "subject_id": "OAS1",
                    "session_id": "OAS1_MR_d0002",
                    "partition": " ",
                    "days_from_entry": 2,
                    "scan_path": "x",
                    "label": "",
                    "is_target_visit": False,
                    "exclusion_reason": "preprocessing_failed:orient",
                },
            ],
        )
        assert partition_assignment(manifest) == {SubjectId("OAS1"): Partition.TEST}
