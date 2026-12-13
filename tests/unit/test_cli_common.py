from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from oasis_dl.cli._common import build_model, check_arm_model, partition_assignment
from oasis_dl.data.dataset import single_scan_collate
from oasis_dl.models.sota_3dsctf import ThreeDSCTF
from oasis_dl.types import Partition, SubjectId

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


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


def _compose(experiment: str) -> DictConfig:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=None):
        return compose(config_name="config", overrides=[f"experiment={experiment}"])


class TestArmModelGuard:
    """An experiment that forgets ``override /model`` composes B1's network, and the run
    would be recorded under the other arm's name. B2 was configured that way until
    2026-12-12."""

    @pytest.fixture(autouse=True)
    def _checkpoint_env(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        # The config only has to compose; nothing here loads weights.
        monkeypatch.setenv("BRAINIAC_CHECKPOINT", str(tmp_path / "brainiac.pt"))

    @pytest.mark.parametrize(
        "experiment", ["baseline_single_scan", "proposed_a_longitudinal", "proposed_b_anatomy"]
    )
    def test_the_ablation_arms_compose_the_model_they_need(self, experiment: str) -> None:
        check_arm_model(_compose(experiment))

    def test_b2_composes_its_own_model_rather_than_b1s(self) -> None:
        cfg = _compose("sota_3dsctf")
        assert cfg.model.name == "sota_3dsctf"
        check_arm_model(cfg)

    def test_b2_builds_its_own_network_unfitted(self) -> None:
        model, collate = build_model(_compose("sota_3dsctf"))
        assert isinstance(model, ThreeDSCTF)
        assert collate is single_scan_collate
        # Patch selection is fitted on the training partition by cli.train, or restored
        # from a checkpoint by cli.evaluate; build_model never fits it.
        assert not model.is_fitted

    def test_an_arm_with_no_model_yet_is_refused(self) -> None:
        # B3's experiment still composes the root default, shared_encoder.
        with pytest.raises(ValueError, match="arm B3 has no model yet"):
            check_arm_model(_compose("sota_longformer"))

    def test_an_arm_composing_another_arms_model_is_refused(self) -> None:
        cfg = _compose("baseline_single_scan")
        cfg.experiment.arm = "PA"
        with pytest.raises(ValueError, match="arm PA needs model 'longitudinal_attention'"):
            build_model(cfg)
