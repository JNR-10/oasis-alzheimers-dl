"""Export the ADR-0010 sample inventory for download scoping (issues #1, #15)."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import hydra
from omegaconf import DictConfig

from oasis_dl.cli import CONFIG_PATH
from oasis_dl.data.sample_export import export_sample_inventory

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="config")
def main(cfg: DictConfig) -> None:
    oasis_root = os.environ.get("OASIS_ROOT")
    if not oasis_root:
        raise RuntimeError("OASIS_ROOT is not set")
    manifest_path = Path(cfg.data.manifest_path)
    session_path, summary_path, counts = export_sample_inventory(
        oasis_root=Path(oasis_root),
        manifest_path=manifest_path,
    )
    log.info("wrote %s", session_path)
    log.info("wrote %s", summary_path)
    log.info(
        "in-sample: %d subjects, %d sessions; raw on disk %d; missing %d",
        counts.sampled_subjects,
        counts.in_sample_sessions,
        counts.raw_t1_on_disk,
        counts.raw_t1_missing,
    )


if __name__ == "__main__":
    main()
