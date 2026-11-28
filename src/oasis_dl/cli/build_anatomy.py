"""Build anatomy target sidecar from the OASIS-3 FreeSurfer spreadsheet (#17)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import cast

import hydra
from omegaconf import DictConfig

from oasis_dl.cli import CONFIG_PATH
from oasis_dl.preprocessing.freesurfer_table import build_anatomy_sidecar

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="config")
def main(cfg: DictConfig) -> None:
    oasis_root = os.environ.get("OASIS_ROOT")
    if not oasis_root:
        raise RuntimeError("OASIS_ROOT is not set")
    manifest_path = Path(cfg.data.manifest_path)
    sidecar = Path(oasis_root) / "manifests" / "anatomy_targets_train.json"
    summary = build_anatomy_sidecar(
        manifest_path=manifest_path,
        oasis_root=Path(oasis_root),
        output_path=sidecar,
        partitions=frozenset({"train"}),
    )
    log.info("anatomy sidecar: %s", summary["output_path"])
    log.info("sessions with targets: %d", summary["n_sessions_with_targets"])
    sanity = cast("dict[str, object]", summary["sanity_check"])
    log.info(
        "sanity directions_match_predecessor_trend: %s",
        sanity["directions_match_predecessor_trend"],
    )


if __name__ == "__main__":
    main()
