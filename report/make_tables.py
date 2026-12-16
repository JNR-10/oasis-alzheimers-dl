"""Generate the report's tables and in-text numbers from the committed run records.

AGENTS.md forbids typed results. Every result number in ``main.tex`` comes from a file
this script writes, and this script reads only committed records:

- ``results/tables/results.csv`` (``make report``): across-seed mean, min and max;
- ``experiments/final/<arm>/seed<k>/results.json``: per-run test metrics and 95%
  subject-bootstrap intervals;
- ``experiments/final/<arm>/seed<k>/history.csv``: validation ROC-AUC per epoch;
- ``experiments/final/paired_differences{,_b1_b2}.csv`` (``make compare``);
- ``experiments/tuning/selection.json``: validation ROC-AUC of each tuning candidate.
- ``docs/data/cohort_balance.csv`` (``scripts/cohort_balance.py``): age, label and
  scanner of the target visits left after preprocessing (Table I, lower block).

Run from the repository root with the standard library only:

    python3 report/make_tables.py

It writes ``report/tables/*.tex``. Re-run it whenever a record changes; never edit the
outputs by hand.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report" / "tables"
ARMS = ("B1", "PA", "PB", "B2")
SEEDS = (1, 2, 3)
# Same rule as the training loop: a new best must beat the old one by more than this.
IMPROVEMENT_EPSILON = 1e-6
# Size of the test partition the detectable differences were computed on.
TEST_SUBJECTS = 60


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def signed(value: float, digits: int = 3) -> str:
    """+0.036 or $-$0.015, so a minus sign typesets as a minus, not a hyphen."""
    text = f"{abs(value):.{digits}f}"
    if round(value, digits) == 0:
        return f"+{text}"
    return f"+{text}" if value > 0 else f"$-${text}"


def sci(value: float) -> str:
    """3e-05 as $3{\\times}10^{-5}$, 1e-4 as $10^{-4}$."""
    mantissa, exponent = f"{value:e}".split("e")
    mantissa_value, power = float(mantissa), int(exponent)
    if mantissa_value == 1:
        return f"$10^{{{power}}}$"
    return f"${mantissa_value:g}{{\\times}}10^{{{power}}}$"


def interval(low: float, high: float, sign: bool = False) -> str:
    show = signed if sign else fmt
    return f"[{show(low)}, {show(high)}]"


def define(lines: list[str], key: str, value: str) -> None:
    lines.append(f"\\expandafter\\def\\csname r@{key}\\endcsname{{{value}}}")


def load_summary() -> dict[tuple[str, str], dict[str, float]]:
    with (ROOT / "results" / "tables" / "results.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    summary = {}
    for row in rows:
        if row["interval_kind"] != "across-seed" or row["n_seeds"] != "3":
            raise ValueError(f"expected three-seed across-seed rows, got {row}")
        summary[(row["arm"], row["metric"])] = {
            "point": float(row["point"]),
            "low": float(row["interval_low"]),
            "high": float(row["interval_high"]),
        }
    return summary


def run_dir(arm: str, seed: int) -> Path:
    return ROOT / "experiments" / "final" / arm / f"seed{seed}"


def best_epoch(arm: str, seed: int) -> tuple[int, int]:
    """Epoch whose checkpoint became best.pt, and the number of epochs trained."""
    best_value, best = -math.inf, -1
    epochs = 0
    with (run_dir(arm, seed) / "history.csv").open() as handle:
        for row in csv.DictReader(handle):
            epochs += 1
            value = float(row["val_roc_auc"])
            if math.isfinite(value) and value > best_value + IMPROVEMENT_EPSILON:
                best_value, best = value, int(float(row["epoch"]))
    return best, epochs


def load_pairs() -> list[dict[str, str]]:
    rows = []
    for name in ("paired_differences.csv", "paired_differences_b1_b2.csv"):
        with (ROOT / "experiments" / "final" / name).open() as handle:
            rows.extend(csv.DictReader(handle))
    return rows


# Pre-preprocessing partition counts, as recorded by the cohort build in
# docs/data/cohort-definition.md ("Resulting cohort"). Quoted, not measured here.
SAMPLED = {
    "train": {"subjects": 180, "impaired": 43, "normal": 137, "targets": 515},
    "val": {"subjects": 60, "impaired": 14, "normal": 46, "targets": 182},
    "test": {"subjects": 60, "impaired": 14, "normal": 46, "targets": 204},
}
PARTITIONS = ("train", "val", "test")
ONE_POINT_FIVE_TESLA = ("model:Avanto", "model:Sonata")  # per docs/data/cohort_balance.md


def pooled(groups: list[tuple[int, float, float]]) -> tuple[float, float]:
    """Mean and sample SD of the union of groups given as (n, mean, sample SD)."""
    total = sum(n for n, _, _ in groups)
    mean = sum(n * m for n, m, _ in groups) / total
    within = sum((n - 1) * sd**2 for n, _, sd in groups)
    between = sum(n * (m - mean) ** 2 for n, m, _ in groups)
    return mean, math.sqrt((within + between) / (total - 1))


def cohort_table(summary: dict[tuple[str, str], dict[str, float]], macros: list[str]) -> None:
    """Table I: sampled partitions, then the preprocessed target visits every arm used."""
    with (ROOT / "docs" / "data" / "cohort_balance.csv").open() as handle:
        rows = {(r["partition"], r["group"]): r for r in csv.DictReader(handle)}
    every = {p: rows[(p, "all")] for p in PARTITIONS}
    impaired = {p: int(rows[(p, "impaired")]["target_visits"]) for p in PARTITIONS}
    targets = {p: int(every[p]["target_visits"]) for p in PARTITIONS}
    subjects = {p: int(every[p]["subjects"]) for p in PARTITIONS}
    low_field = {p: sum(int(every[p][k]) for k in ONE_POINT_FIVE_TESLA) for p in PARTITIONS}

    # The balance file and the run records must describe the same test population.
    if targets["test"] != int(summary[("B1", "n")]["point"]) or impaired["test"] != int(
        summary[("B1", "n_impaired")]["point"]
    ):
        raise ValueError("cohort_balance.csv disagrees with the test runs' visit counts")
    if subjects["test"] != int(summary[("B1", "per_subject_n")]["point"]):
        raise ValueError("cohort_balance.csv disagrees with the test runs' subject count")

    total_targets = sum(targets.values())
    total_impaired = sum(impaired.values())
    ages = {p: (int(every[p]["age_n"]), float(every[p]["age_mean"]), float(every[p]["age_sd"]))
            for p in PARTITIONS}
    age_mean, age_sd = pooled(list(ages.values()))
    age_n = sum(n for n, _, _ in ages.values())

    def pct(part: int, whole: int) -> str:
        return f"{100 * part / whole:.1f}"

    cells = {
        "Subjects": [str(SAMPLED[p]["subjects"]) for p in PARTITIONS]
        + [str(sum(SAMPLED[p]["subjects"] for p in PARTITIONS))],
        "Impaired / normal subjects": [
            f"{SAMPLED[p]['impaired']} / {SAMPLED[p]['normal']}" for p in PARTITIONS
        ]
        + [
            f"{sum(SAMPLED[p]['impaired'] for p in PARTITIONS)} / "
            f"{sum(SAMPLED[p]['normal'] for p in PARTITIONS)}"
        ],
        "Target visits": [str(SAMPLED[p]["targets"]) for p in PARTITIONS]
        + [str(sum(SAMPLED[p]["targets"] for p in PARTITIONS))],
    }
    after = {
        "Subjects": [str(subjects[p]) for p in PARTITIONS] + [str(sum(subjects.values()))],
        "Target visits": [str(targets[p]) for p in PARTITIONS] + [str(total_targets)],
        "Impaired target visits, \\%": [pct(impaired[p], targets[p]) for p in PARTITIONS]
        + [pct(total_impaired, total_targets)],
        "Age, mean (SD), years": [
            f"{ages[p][1]:.1f} ({ages[p][2]:.1f})" for p in PARTITIONS
        ]
        + [f"{age_mean:.1f} ({age_sd:.1f})"],
        "Scanned at 3\\,T, \\%": [
            pct(targets[p] - low_field[p], targets[p]) for p in PARTITIONS
        ]
        + [pct(total_targets - sum(low_field.values()), total_targets)],
    }

    def block(title: str, content: dict[str, list[str]]) -> list[str]:
        out = [f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}} \\\\"]
        out += [f"\\quad {name} & " + " & ".join(values) + " \\\\" for name, values in content.items()]
        return out

    table = [
        "% Generated by report/make_tables.py. Upper block: docs/data/cohort-definition.md.",
        "% Lower block: docs/data/cohort_balance.csv (scripts/cohort_balance.py). Do not edit.",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        " & Train & Validation & Test & Total \\\\",
        "\\midrule",
        *block("Sampled, before preprocessing", cells),
        "\\midrule",
        *block("Used by every arm, after preprocessing", after),
        "\\bottomrule",
        "\\end{tabular}",
    ]
    (OUT / "cohort.tex").write_text("\n".join(table) + "\n", encoding="utf-8")

    define(macros, "cohort@age_n", str(age_n))
    define(macros, "cohort@targets", str(total_targets))
    gaps = [
        float(rows[(p, "impaired")]["age_mean"]) - float(rows[(p, "cognitively normal")]["age_mean"])
        for p in PARTITIONS
    ]
    define(macros, "cohort@agegap@min", f"{min(gaps):.1f}")
    define(macros, "cohort@agegap@max", f"{max(gaps):.1f}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = load_summary()
    macros = [
        "% Generated by report/make_tables.py from committed run records. Do not edit.",
        "% \\res{<key>} prints a number; an unknown key prints ?? and warns.",
    ]

    # --- across-seed summary: mean [min, max] per arm and metric -------------------
    for (arm, metric), cell in summary.items():
        for part in ("point", "low", "high"):
            value = cell[part]
            # Counts (n, n_impaired) are whole numbers and print as such.
            text = str(int(value)) if value.is_integer() else fmt(value)
            define(macros, f"{arm}@{metric}@{part}", text)
        define(macros, f"{arm}@{metric}@spread", fmt(cell["high"] - cell["low"]))
    for first, second in (("B1", "PA"), ("PA", "PB"), ("B1", "B2")):
        gap = summary[(second, "roc_auc")]["point"] - summary[(first, "roc_auc")]["point"]
        define(macros, f"gap@{first}@{second}", signed(gap))
        define(macros, f"absgap@{first}@{second}", fmt(abs(gap)))

    metrics = (
        ("roc_auc", "ROC-AUC"),
        ("per_subject_roc_auc", "ROC-AUC (subj.)"),
        ("balanced_accuracy", "Bal.\\ acc."),
        ("sensitivity", "Sens."),
        ("specificity", "Spec."),
        ("macro_f1", "Macro-F1"),
    )
    roles = {
        "B1": "B1 (single scan)",
        "PA": "PA (longitudinal)",
        "PB": "PB (PA + anatomy)",
        "B2": "B2 (3DSC-TF)$^\\dagger$",
    }
    table = [
        "% Generated by report/make_tables.py from results/tables/results.csv. Do not edit.",
        "\\begin{tabular}{l" + "c" * len(metrics) + "}",
        "\\toprule",
        "Arm & " + " & ".join(label for _, label in metrics) + " \\\\",
        "\\midrule",
    ]
    for arm in ARMS:
        cells = []
        for metric, _ in metrics:
            cell = summary[(arm, metric)]
            cells.append(
                f"\\makecell{{{fmt(cell['point'])}\\\\[-1pt]"
                f"{{\\scriptsize {interval(cell['low'], cell['high'])}}}}}"
            )
        if arm == "B2":
            table.append("\\midrule")
        table.append(f"{roles[arm]} & " + " & ".join(cells) + " \\\\")
    table += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "main_results.tex").write_text("\n".join(table) + "\n", encoding="utf-8")

    # --- per-run: test ROC-AUC with its 95% subject bootstrap, and best epoch --------
    per_run = [
        "% Generated by report/make_tables.py from experiments/final/*/seed*/"
        "{results.json,history.csv}. Do not edit.",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "Arm & Seed 1 & Seed 2 & Seed 3 \\\\",
        "\\midrule",
    ]
    half_widths: list[float] = []
    for arm in ARMS:
        cells = []
        for seed in SEEDS:
            record = json.loads((run_dir(arm, seed) / "results.json").read_text())
            if record["partition"] != "test" or record["arm"] != arm:
                raise ValueError(f"unexpected record for {arm} seed {seed}")
            auc = record["intervals"]["roc_auc"]
            epoch, trained = best_epoch(arm, seed)
            define(macros, f"run@{arm}@{seed}@auc", fmt(auc["point"]))
            define(macros, f"run@{arm}@{seed}@low", fmt(auc["lower"]))
            define(macros, f"run@{arm}@{seed}@high", fmt(auc["upper"]))
            define(macros, f"run@{arm}@{seed}@best", str(epoch))
            define(macros, f"run@{arm}@{seed}@epochs", str(trained))
            cells.append(
                f"\\makecell{{{fmt(auc['point'])} {{\\scriptsize "
                f"{interval(auc['lower'], auc['upper'])}}}\\\\[-1pt]"
                f"{{\\scriptsize best epoch {epoch} of {trained}}}}}"
            )
            half_widths.append((auc["upper"] - auc["lower"]) / 2)
        if arm == "B2":
            per_run.append("\\midrule")
        per_run.append(f"{arm} & " + " & ".join(cells) + " \\\\")
    per_run += ["\\bottomrule", "\\end{tabular}"]
    define(macros, "run@halfmin", fmt(min(half_widths), 2))
    define(macros, "run@halfmax", fmt(max(half_widths), 2))
    (OUT / "per_run.tex").write_text("\n".join(per_run) + "\n", encoding="utf-8")

    # --- paired subject-bootstrap differences ---------------------------------------
    pairs = load_pairs()
    paired = [
        "% Generated by report/make_tables.py from experiments/final/"
        "paired_differences{,_b1_b2}.csv. Do not edit.",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Comparison & Seed & $\\Delta$ROC-AUC & 95\\% interval & Detectable \\\\",
        "\\midrule",
    ]
    previous = None
    for row in pairs:
        if row["dirty"] != "False":
            raise ValueError(f"paired difference computed on a dirty checkout: {row}")
        first, second, seed = row["first"], row["second"], int(row["seed"])
        diff, low, high = float(row["difference"]), float(row["lower"]), float(row["upper"])
        det = float(row["detectable"])
        key = f"pd@{first}@{second}@{seed}"
        define(macros, f"{key}@diff", signed(diff))
        define(macros, f"{key}@ci", interval(low, high, sign=True))
        define(macros, f"{key}@det", fmt(det))
        if previous is not None and (first, second) != previous:
            paired.append("\\midrule")
        previous = (first, second)
        label = f"{first} $\\rightarrow$ {second}"
        if second == "B2":
            label += "$^\\ddagger$"
        paired.append(
            f"{label} & {seed} & {signed(diff)} & {interval(low, high, sign=True)} & {fmt(det)} \\\\"
        )
    paired += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "paired.tex").write_text("\n".join(paired) + "\n", encoding="utf-8")

    for first, second in dict.fromkeys((r["first"], r["second"]) for r in pairs):
        rows = [r for r in pairs if (r["first"], r["second"]) == (first, second)]
        diffs = [float(r["difference"]) for r in rows]
        dets = [float(r["detectable"]) for r in rows]
        mean = sum(diffs) / len(diffs)
        key = f"pd@{first}@{second}"
        define(macros, f"{key}@mean", signed(mean))
        define(macros, f"{key}@detmin", fmt(min(dets)))
        define(macros, f"{key}@detmax", fmt(max(dets)))
        define(macros, f"{key}@nseeds", str(len(rows)))
        # Rough extrapolation, stated as such in the text: a detectable difference
        # shrinks roughly as 1/sqrt(n subjects), so detecting |mean| needs about
        # n * (detectable / |mean|)^2 test subjects. Not a power analysis.
        if abs(mean) > 0:
            need = [TEST_SUBJECTS * (d / abs(mean)) ** 2 for d in dets]
            define(macros, f"{key}@needmin", str(int(round(min(need), -1))))
            define(macros, f"{key}@needmax", str(int(round(max(need), -1))))

    # --- tuning on validation ---------------------------------------------------------
    selection = json.loads((ROOT / "experiments" / "tuning" / "selection.json").read_text())
    tuning = [
        "% Generated by report/make_tables.py from experiments/tuning/selection.json. "
        "Do not edit.",
        "\\begin{tabular}{llccc}",
        "\\toprule",
        "Arm & Tuned & \\multicolumn{3}{c}{Validation ROC-AUC per candidate} \\\\",
        "\\midrule",
    ]
    names = {"training.learning_rate": "$\\eta$", "training.anatomy_weight": "$\\lambda$"}
    for arm in ARMS:
        entry = selection["arms"][arm]
        cells, header = [], None
        for candidate in entry["candidates"]:
            tuned = [k for k in candidate["overrides"] if k != "training.learning_rate"] or [
                "training.learning_rate"
            ]
            header = names[tuned[0]]
            value = candidate["overrides"][tuned[0]]
            text = f"{sci(value) if header == names['training.learning_rate'] else f'{value:g}'}: {fmt(candidate['validation_roc_auc'])}"
            if candidate["label"] == entry["label"]:
                text = f"\\textbf{{{text}}}"
            cells.append(text)
        if arm == "B2":
            tuning.append("\\midrule")
        tuning.append(f"{arm} & {header} & " + " & ".join(cells) + " \\\\")
        define(macros, f"tune@{arm}@chosen", f"{fmt(entry['validation_roc_auc'])}")
        scores = [c["validation_roc_auc"] for c in entry["candidates"]]
        define(macros, f"tune@{arm}@range", fmt(max(scores) - min(scores), 4))
    tuning += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tuning.tex").write_text("\n".join(tuning) + "\n", encoding="utf-8")
    if selection["tuning_seed"] != 42:
        raise ValueError("the text says tuning used seed 42")

    cohort_table(summary, macros)

    macros.append(
        "\\newcommand{\\res}[1]{\\ifcsname r@#1\\endcsname\\csname r@#1\\endcsname"
        "\\else\\textbf{??}\\GenericWarning{}{report: undefined result #1}\\fi}"
    )
    (OUT / "numbers.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")
    print(f"wrote {len(list(OUT.glob('*.tex')))} files to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
