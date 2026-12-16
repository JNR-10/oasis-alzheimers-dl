"""Cohort balance: age and scanner by partition and by label.

Fills the *Cohort balance* section of docs/data/cohort-definition.md, so that a
difference between arms can be checked against a difference in who is in them, and
so that a covariate that leans with the label is named as a candidate shortcut.

Writes numbers only (no subject or session ID) to docs/data/cohort_balance.{csv,md}.
Every age cell covers at least 12 subjects. Scanner-model counts are shown exactly:
they describe a site's equipment, not a person, and suppressing small ones would not
hide them anyway, since each row's total is given.

Unit: the **target visit**, the unit every arm is scored on. Subject counts are given
beside it. Sex and education are not reported: neither is in the two metadata files
available (the UDSa1 extract has age at visit only).

Inputs, passed explicitly because they are not part of the pipeline's data contract
(see docs/data/access-log.md for where the two OASIS-3 files came from):

- the frozen cohort manifest (oasis3_cohort.csv): partition, label, target visits
- OASIS3_UDSa1_participant_demo.csv: age at each UDSa1 form. A scan's age is the
  nearest form's age, moved by the days between that form and the scan.
- OASIS3_MR_json.csv: scanner model and field strength per T1w scan

Usage:
    python scripts/cohort_balance.py \
        --manifest <OASIS_ROOT>/manifests/oasis3_cohort.csv \
        --uds-a1 <OASIS_ROOT>/metadata/OASIS3_UDSa1_participant_demo.csv \
        --mr-json <OASIS_ROOT>/metadata/OASIS3_MR_json.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

_SESSION_RE = re.compile(r"^(OAS\d+)_MR_d(\d+)$")
PARTITIONS = ("train", "val", "test")
DAYS_PER_YEAR = 365.25


def included_scans(manifest_path: Path) -> pd.DataFrame:
    """The 924 preprocessed scans, with the day of each scan parsed from its session."""
    manifest = pd.read_csv(manifest_path)
    scans = manifest[manifest["exclusion_reason"].isna()].copy()
    parsed = scans["session_id"].str.extract(_SESSION_RE)
    if parsed.isna().any().any():
        raise ValueError("a session_id does not look like <subject>_MR_d<day>")
    scans["scan_day"] = parsed[1].astype(int)
    return scans


def attach_age(scans: pd.DataFrame, uds_a1_path: Path) -> pd.Series:
    """Age at each scan, from the subject's nearest UDSa1 form; NaN without one."""
    uds = pd.read_csv(uds_a1_path)[["OASISID", "days_to_visit", "age at visit"]].dropna()
    forms = dict(list(uds.groupby("OASISID")))

    def age(row: pd.Series) -> float:
        group = forms.get(row["subject_id"])
        if group is None:
            return float("nan")
        gaps = (group["days_to_visit"] - row["scan_day"]).abs()
        nearest = group.loc[gaps.idxmin()]
        return (
            float(nearest["age at visit"])
            + (row["scan_day"] - float(nearest["days_to_visit"])) / DAYS_PER_YEAR
        )

    return scans.apply(age, axis=1)


def attach_scanner(scans: pd.DataFrame, mr_json_path: Path) -> pd.DataFrame:
    """Scanner model and field strength of each scan's session (first T1w row)."""
    mr = pd.read_csv(
        mr_json_path,
        usecols=["label", "scan category", "ManufacturersModelName", "MagneticFieldStrength"],
    )
    t1w = mr[mr["scan category"] == "T1w"].drop_duplicates(subset=["label"])
    t1w = t1w.rename(columns={"label": "session_id"})
    merged = scans.merge(
        t1w[["session_id", "ManufacturersModelName", "MagneticFieldStrength"]],
        on="session_id",
        how="left",
    )
    merged.index = scans.index
    return merged[["ManufacturersModelName", "MagneticFieldStrength"]]


def balance_rows(scans: pd.DataFrame) -> list[dict[str, object]]:
    """One row per partition and label group, on target visits."""
    rows: list[dict[str, object]] = []
    targets = scans[scans["is_target_visit"]]
    for partition in PARTITIONS:
        in_partition = targets[targets["partition"] == partition]
        for group, frame in (
            ("all", in_partition),
            ("impaired", in_partition[in_partition["label"] == 1]),
            ("cognitively normal", in_partition[in_partition["label"] == 0]),
        ):
            ages = frame["age"].dropna()
            field = frame["MagneticFieldStrength"].dropna()
            row: dict[str, object] = {
                "partition": partition,
                "group": group,
                "subjects": int(frame["subject_id"].nunique()),
                "target_visits": len(frame),
                "age_n": len(ages),
                "age_mean": float(ages.mean()) if len(ages) else np.nan,
                "age_sd": float(ages.std()) if len(ages) > 1 else np.nan,
                "age_q1": float(ages.quantile(0.25)) if len(ages) else np.nan,
                "age_median": float(ages.median()) if len(ages) else np.nan,
                "age_q3": float(ages.quantile(0.75)) if len(ages) else np.nan,
                "scanner_n": len(field),
                "frac_3t": float((field >= 2.0).mean()) if len(field) else np.nan,
            }
            models = frame["ManufacturersModelName"].dropna().value_counts()
            for model, count in models.items():
                row[f"model:{model}"] = int(count)
            rows.append(row)
    return rows


def _markdown(frame: pd.DataFrame, coverage: dict[str, int]) -> str:
    models = sorted(c for c in frame.columns if c.startswith("model:"))
    lines = [
        "# Cohort balance by partition and label",
        "",
        "Generated by `scripts/cohort_balance.py`; do not edit by hand. Unit: target "
        "visits (the unit every arm is scored on), with distinct subjects beside them. "
        "A subject can contribute several target visits, so these describe the scored "
        "visits rather than independent people. Age is taken from the nearest UDSa1 form, "
        "moved by the days between form and scan. Sex and education are not available "
        "in the metadata used. 1.5T models: Avanto, Sonata; the rest are 3T.",
        "",
        f"Coverage over the {coverage['scans']} preprocessed scans: age for "
        f"{coverage['age']}, scanner for {coverage['scanner']}.",
        "",
        "| Partition | Group | Subjects | Target visits | Age, mean (SD) | Age, median "
        "[IQR] | 3T |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, row in frame.iterrows():
        lines.append(
            f"| {row['partition']} | {row['group']} | {row['subjects']} | "
            f"{row['target_visits']} | {row['age_mean']:.1f} ({row['age_sd']:.1f}) | "
            f"{row['age_median']:.1f} [{row['age_q1']:.1f}, {row['age_q3']:.1f}] | "
            f"{row['frac_3t']:.0%} |"
        )
    lines += [
        "",
        "## Scanner model (target visits)",
        "",
        "| Partition | Group | " + " | ".join(m.removeprefix("model:") for m in models) + " |",
        "|---|---|" + "---|" * len(models),
    ]
    for _, row in frame.iterrows():
        cells = " | ".join(str(int(row[m])) for m in models)
        lines.append(f"| {row['partition']} | {row['group']} | {cells} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--uds-a1", type=Path, required=True)
    parser.add_argument("--mr-json", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/data/cohort_balance"),
        help="output path without extension",
    )
    args = parser.parse_args(argv)

    scans = included_scans(args.manifest)
    scans["age"] = attach_age(scans, args.uds_a1)
    scans = scans.join(attach_scanner(scans, args.mr_json))
    coverage = {
        "scans": len(scans),
        "age": int(scans["age"].notna().sum()),
        "scanner": int(scans["MagneticFieldStrength"].notna().sum()),
    }

    frame = pd.DataFrame(balance_rows(scans))
    model_columns = sorted(c for c in frame.columns if c.startswith("model:"))
    frame[model_columns] = frame[model_columns].fillna(0).astype(int)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    csv_path = args.out.with_suffix(".csv")
    frame.to_csv(csv_path, index=False, encoding="utf-8", float_format="%.4f")
    md_path = args.out.with_suffix(".md")
    md_path.write_text(_markdown(frame, coverage), encoding="utf-8")
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
