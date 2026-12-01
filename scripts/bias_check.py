"""Check whether the 994-session preprocessing run's 70 exclusions are random.

Compares the 70 sessions rejected at the `orient` stage (rule 4a,
docs/data/cohort-definition.md) against the 924 that succeeded, on three
covariates: scanner, age at visit, and label. Writes numbers only (no
subject or session ID) to docs/data/exclusion_bias_check.{csv,md}.

Needs three files that are not part of the pipeline's regular data contract,
so they are passed explicitly rather than read from OASIS_ROOT:

- the preprocessing run's stage_results.jsonl (under
  <OASIS_ROOT>/manifests/preprocess_runs/<run>/), to find which sessions
  failed and at which stage
- the frozen cohort manifest (oasis3_cohort.csv), for partition and label
- OASIS-3's OASIS3_MR_json.csv (scanner fields per T1w scan) and
  OASIS3_UDSa1_participant_demo.csv (age at visit per UDSa1 form), both
  from the fuller OASIS-3 metadata archive, not the MRI-only preprocess pack
  (see docs/data/access-log.md for where these came from)

Usage:
    python scripts/bias_check.py \
        --stage-log <OASIS_ROOT>/manifests/preprocess_runs/<run>/stage_results.jsonl \
        --manifest <OASIS_ROOT>/manifests/oasis3_cohort.csv \
        --mr-json data/OASIS3_MR_json.csv \
        --uds-a1 data/OASIS3_UDSa1_participant_demo.csv
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import TypedDict

import pandas as pd

_SESSION_RE = re.compile(r"^(OAS\d+)_MR_d(\d+)$")


class LabelLean(TypedDict):
    failed_n_known_label: int
    failed_impaired_rate: float | None
    succeeded_n_known_label: int
    succeeded_impaired_rate: float | None


class AgeLean(TypedDict):
    failed_n: int
    failed_mean_age: float | None
    failed_median_age: float | None
    rest_n: int
    rest_mean_age: float | None
    rest_median_age: float | None


class ScannerLean(TypedDict):
    failed_n: int
    failed_n_1_5t: int
    rest_n: int
    rest_n_1_5t: int


def failed_and_attempted(stage_log: Path) -> tuple[set[str], set[str]]:
    failed: set[str] = set()
    attempted: set[str] = set()
    with stage_log.open() as handle:
        for line in handle:
            record = json.loads(line)
            attempted.add(record["session_id"])
            for stage in record["stages"]:
                if not stage["succeeded"]:
                    failed.add(record["session_id"])
                    break
    return failed, attempted


def label_lean(manifest_path: Path, failed: set[str]) -> LabelLean:
    manifest = pd.read_csv(manifest_path)
    attempted_rows = manifest[manifest["session_id"].isin(failed) | manifest["partition"].notna()]
    failed_rows = attempted_rows[attempted_rows["session_id"].isin(failed)]
    succeeded_rows = attempted_rows[~attempted_rows["session_id"].isin(failed)]

    failed_known = failed_rows["label"].dropna()
    succeeded_known = succeeded_rows["label"].dropna()
    return {
        "failed_n_known_label": len(failed_known),
        "failed_impaired_rate": float(failed_known.mean()) if len(failed_known) else None,
        "succeeded_n_known_label": len(succeeded_known),
        "succeeded_impaired_rate": float(succeeded_known.mean()) if len(succeeded_known) else None,
    }


def age_lean(uds_a1_path: Path, failed: set[str], attempted: set[str]) -> AgeLean:
    uds = pd.read_csv(uds_a1_path)[["OASISID", "days_to_visit", "age at visit"]].dropna()
    by_subject = {
        subject: group[["days_to_visit", "age at visit"]].reset_index(drop=True)
        for subject, group in uds.groupby("OASISID")
    }

    def nearest_age(session_id: str) -> float | None:
        match = _SESSION_RE.match(session_id)
        if not match:
            return None
        subject, day = match.group(1), int(match.group(2))
        group = by_subject.get(subject)
        if group is None or len(group) == 0:
            return None
        idx = (group["days_to_visit"] - day).abs().idxmin()
        return float(group.loc[idx, "age at visit"])

    failed_ages = pd.Series(
        [a for a in (nearest_age(s) for s in failed) if a is not None], dtype=float
    )
    rest_ages = pd.Series(
        [a for a in (nearest_age(s) for s in (attempted - failed)) if a is not None], dtype=float
    )
    return {
        "failed_n": len(failed_ages),
        "failed_mean_age": float(failed_ages.mean()) if len(failed_ages) else None,
        "failed_median_age": float(failed_ages.median()) if len(failed_ages) else None,
        "rest_n": len(rest_ages),
        "rest_mean_age": float(rest_ages.mean()) if len(rest_ages) else None,
        "rest_median_age": float(rest_ages.median()) if len(rest_ages) else None,
    }


def scanner_lean(mr_json_path: Path, failed: set[str], attempted: set[str]) -> ScannerLean:
    mr = pd.read_csv(
        mr_json_path,
        usecols=["label", "scan category", "ManufacturersModelName", "MagneticFieldStrength"],
    )
    t1w = mr[mr["scan category"] == "T1w"].drop_duplicates(subset=["label"])
    t1w_attempted = t1w[t1w["label"].isin(attempted)]
    failed_scans = t1w_attempted[t1w_attempted["label"].isin(failed)]
    rest_scans = t1w_attempted[~t1w_attempted["label"].isin(failed)]

    def at_1_5t(frame: pd.DataFrame) -> int:
        return int((frame["MagneticFieldStrength"] < 2.0).sum())

    return {
        "failed_n": len(failed_scans),
        "failed_n_1_5t": at_1_5t(failed_scans),
        "rest_n": len(rest_scans),
        "rest_n_1_5t": at_1_5t(rest_scans),
    }


def _markdown(label: LabelLean, age: AgeLean, scanner: ScannerLean) -> str:
    lines = [
        "# Exclusion bias check",
        "",
        "Generated by `python scripts/bias_check.py`; do not edit by hand.",
        "Compares the 70 sessions rejected at the `orient` stage against the 924 that"
        " succeeded. Age uses the nearest UDSa1 form per subject, which treats sessions"
        " as independent even though one subject contributes several; read it as"
        " descriptive, not a significance claim.",
        "",
        "| Covariate | Excluded (70) | Rest (924) |",
        "|---|---|---|",
        (
            f"| Impaired rate (known-label only) | "
            f"{label['failed_impaired_rate']:.1%} (n={label['failed_n_known_label']}) | "
            f"{label['succeeded_impaired_rate']:.1%} (n={label['succeeded_n_known_label']}) |"
        ),
        (
            f"| Mean age at visit | {age['failed_mean_age']:.1f} (n={age['failed_n']}) | "
            f"{age['rest_mean_age']:.1f} (n={age['rest_n']}) |"
        ),
        (
            f"| Median age at visit | {age['failed_median_age']:.1f} | "
            f"{age['rest_median_age']:.1f} |"
        ),
        (
            f"| On a 1.5T scanner | {scanner['failed_n_1_5t']}/{scanner['failed_n']} "
            f"({scanner['failed_n_1_5t'] / scanner['failed_n']:.1%}) | "
            f"{scanner['rest_n_1_5t']}/{scanner['rest_n']} "
            f"({scanner['rest_n_1_5t'] / scanner['rest_n']:.1%}) |"
        ),
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-log", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mr-json", type=Path, required=True)
    parser.add_argument("--uds-a1", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/data/exclusion_bias_check"),
        help="output path without extension",
    )
    args = parser.parse_args(argv)

    failed, attempted = failed_and_attempted(args.stage_log)
    label = label_lean(args.manifest, failed)
    age = age_lean(args.uds_a1, failed, attempted)
    scanner = scanner_lean(args.mr_json, failed, attempted)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        [
            {
                "covariate": "impaired_rate",
                "group": "excluded",
                "n": label["failed_n_known_label"],
                "value": label["failed_impaired_rate"],
            },
            {
                "covariate": "impaired_rate",
                "group": "rest",
                "n": label["succeeded_n_known_label"],
                "value": label["succeeded_impaired_rate"],
            },
            {
                "covariate": "mean_age",
                "group": "excluded",
                "n": age["failed_n"],
                "value": age["failed_mean_age"],
            },
            {
                "covariate": "mean_age",
                "group": "rest",
                "n": age["rest_n"],
                "value": age["rest_mean_age"],
            },
            {
                "covariate": "median_age",
                "group": "excluded",
                "n": age["failed_n"],
                "value": age["failed_median_age"],
            },
            {
                "covariate": "median_age",
                "group": "rest",
                "n": age["rest_n"],
                "value": age["rest_median_age"],
            },
            {
                "covariate": "frac_1_5t",
                "group": "excluded",
                "n": scanner["failed_n"],
                "value": scanner["failed_n_1_5t"] / scanner["failed_n"],
            },
            {
                "covariate": "frac_1_5t",
                "group": "rest",
                "n": scanner["rest_n"],
                "value": scanner["rest_n_1_5t"] / scanner["rest_n"],
            },
        ]
    )
    csv_path = args.out.with_suffix(".csv")
    frame.to_csv(csv_path, index=False, encoding="utf-8")
    md_path = args.out.with_suffix(".md")
    md_path.write_text(_markdown(label, age, scanner), encoding="utf-8")
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
