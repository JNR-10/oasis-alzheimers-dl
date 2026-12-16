"""Build ``report/main_single.tex``: the whole report as one file, for pasting into Overleaf.

It is ``main.tex`` with everything it reads folded in:

- every ``\\res{...}`` number written out, from ``tables/numbers.tex``;
- every ``\\input{tables/...}`` table inlined;
- ``references.bib`` embedded with ``filecontents*``, so BibTeX still runs;
- the two plots redrawn as pgfplots from the same committed run records the PNG/PDF
  figures were drawn from, so the file needs no uploaded images.

Run from the repository root (standard library only):

    python3 report/build_single.py

It regenerates the tables first, so the single file can never lag the records. Edit
``main.tex``, not the output.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_tables  # noqa: E402

ROOT = HERE.parent
ARMS = make_tables.ARMS
SEEDS = make_tables.SEEDS
# The palette figures.py draws with, so these plots match the committed figures.
COLOURS = {"B1": "2A78D6", "PA": "EB6834", "PB": "1BAF7A", "B2": "EDA100"}


def numbers() -> dict[str, str]:
    text = (HERE / "tables" / "numbers.tex").read_text(encoding="utf-8")
    return dict(re.findall(r"\\csname r@(.+?)\\endcsname\{(.*)\}$", text, flags=re.M))


def run_record(arm: str, seed: int) -> dict:
    return json.loads((make_tables.run_dir(arm, seed) / "results.json").read_text())


def history(arm: str, seed: int) -> list[tuple[int, float]]:
    with (make_tables.run_dir(arm, seed) / "history.csv").open() as handle:
        return [(int(float(r["epoch"])), float(r["val_roc_auc"])) for r in csv.DictReader(handle)]


def auc_figure(values: dict[str, str]) -> str:
    """Test ROC-AUC per arm: bars are the three-seed mean, dots the seeds."""
    panels = []
    for title, mean_key, run_key in (
        ("Per visit", "roc_auc", "metrics"),
        ("Per subject", "per_subject_roc_auc", "per_subject_metrics"),
    ):
        lines = [f"\\nextgroupplot[title={{{title}}}]"]
        for arm in ARMS:
            mean = values[f"{arm}@{mean_key}@point"]
            lines.append(
                f"\\addplot[ybar, bar width=17pt, bar shift=0pt, fill=arm{arm}!35, "
                f"draw=none] coordinates {{({arm},{mean})}};"
            )
        for arm in ARMS:
            seeds = " ".join(
                f"({arm},{run_record(arm, seed)[run_key]['roc_auc']:.4f})" for seed in SEEDS
            )
            lines.append(
                f"\\addplot[only marks, mark=*, mark size=1.9pt, color=arm{arm}, "
                f"mark options={{draw=white, line width=0.5pt}}] coordinates {{{seeds}}};"
            )
        for arm in ARMS:
            mean = values[f"{arm}@{mean_key}@point"]
            lines.append(f"\\node[font=\\scriptsize] at (axis cs:{arm},0.06) {{{mean}}};")
        panels.append("\n".join(lines))
    return (
        "\\begin{tikzpicture}\n"
        "\\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.3cm,\n"
        "    ylabels at=edge left},\n"
        "  scale only axis, width=0.36\\textwidth, height=3.9cm,\n"
        "  ymin=0, ymax=1, ytick={0,0.2,0.4,0.6,0.8,1},\n"
        "  symbolic x coords={B1,PA,PB,B2}, xtick={B1,PA,PB,B2}, enlarge x limits=0.18,\n"
        "  ylabel={Test ROC-AUC}, ymajorgrids, grid style={color=gridgrey},\n"
        "  extra y ticks={0.5}, extra y tick labels={},\n"
        "  extra y tick style={grid=major, grid style={dashed, black!70}},\n"
        "  axis lines*=left, tick label style={font=\\footnotesize},\n"
        "  label style={font=\\footnotesize}, title style={font=\\footnotesize}]\n"
        + "\n".join(panels)
        + "\n\\end{groupplot}\n\\end{tikzpicture}"
    )


def curves_figure() -> str:
    """Validation ROC-AUC per epoch, one line per final seed, one panel per arm."""
    panels = []
    for arm in ARMS:
        lines = [f"\\nextgroupplot[title={{{arm} (3 seeds)}}]"]
        for seed in SEEDS:
            points = " ".join(f"({epoch},{value:.4f})" for epoch, value in history(arm, seed))
            lines.append(
                f"\\addplot[color=arm{arm}, line width=0.9pt, mark=none] coordinates {{{points}}};"
            )
        panels.append("\n".join(lines))
    return (
        "\\begin{tikzpicture}\n"
        "\\begin{groupplot}[group style={group size=4 by 1, horizontal sep=0.45cm,\n"
        "    yticklabels at=edge left, ylabels at=edge left},\n"
        "  scale only axis, width=0.195\\textwidth, height=3.2cm,\n"
        "  ymin=0, ymax=1, ytick={0,0.2,0.4,0.6,0.8,1}, xmin=0,\n"
        "  xlabel={Epoch}, ylabel={Validation ROC-AUC}, ymajorgrids, xmajorgrids,\n"
        "  grid style={color=gridgrey}, axis lines*=left,\n"
        "  tick label style={font=\\footnotesize}, label style={font=\\footnotesize},\n"
        "  title style={font=\\footnotesize}]\n"
        + "\n".join(panels)
        + "\n\\end{groupplot}\n\\end{tikzpicture}"
    )


def substitute(tex: str, values: dict[str, str]) -> str:
    def value(key: str) -> str:
        if key not in values:
            raise KeyError(f"main.tex uses an undefined result: {key}")
        return values[key]

    tex = re.sub(r"\\aucrange\{([^}]+)\}",
                 lambda m: f"[{value(m[1] + '@roc_auc@low')}, {value(m[1] + '@roc_auc@high')}]", tex)
    tex = re.sub(r"\\sauc\{([^}]+)\}", lambda m: value(f"{m[1]}@per_subject_roc_auc@point"), tex)
    tex = re.sub(r"\\auc\{([^}]+)\}", lambda m: value(f"{m[1]}@roc_auc@point"), tex)
    return re.sub(r"\\res\{([^}]+)\}", lambda m: value(m[1]), tex)


def replace_once(tex: str, old: str, new: str) -> str:
    if tex.count(old) != 1:
        raise ValueError(f"expected exactly one occurrence of {old!r}")
    return tex.replace(old, new)


def main() -> None:
    make_tables.main()
    values = numbers()
    tex = (HERE / "main.tex").read_text(encoding="utf-8")

    # Drop main.tex's own header comment; the single file gets its own below.
    tex = tex[tex.index("\\documentclass") :]
    tex = replace_once(tex, "\\input{tables/numbers}\n", "")
    tex = re.sub(r"% Shorthands over the generated numbers\.\n(\\newcommand\{\\(auc|aucrange|sauc)\}.*\n)+",
                 "", tex)
    tex = replace_once(tex, "\\graphicspath{{figures/}{../results/figures/}}\n", "")
    tex = replace_once(
        tex,
        "\\usetikzlibrary{positioning,arrows.meta}\n",
        "\\usetikzlibrary{positioning,arrows.meta}\n\\usepackage{pgfplots}\n"
        "\\pgfplotsset{compat=1.17}\n\\usepgfplotslibrary{groupplots}\n"
        + "".join(f"\\definecolor{{arm{a}}}{{HTML}}{{{c}}}\n" for a, c in COLOURS.items())
        + "\\definecolor{gridgrey}{HTML}{E4E3DF}\n",
    )
    tex = replace_once(
        tex, "\\includegraphics[width=0.86\\textwidth]{roc_auc_by_arm.pdf}", auc_figure(values)
    )
    tex = replace_once(
        tex, "\\includegraphics[width=\\textwidth]{validation_curves.pdf}", curves_figure()
    )
    for name in ("cohort", "main_results", "per_run", "paired", "tuning"):
        table = (HERE / "tables" / f"{name}.tex").read_text(encoding="utf-8").rstrip("\n")
        tex = replace_once(tex, f"\\input{{tables/{name}}}", table)
    tex = substitute(tex, values)
    if "\\input{" in tex or "\\res{" in tex or "\\includegraphics" in tex:
        raise ValueError("something main.tex reads was not folded in")

    bib = (HERE / "references.bib").read_text(encoding="utf-8").rstrip("\n")
    header = (
        "% Single-file version of the final report, for Overleaf: paste into an empty\n"
        "% project's main.tex and compile (pdfLaTeX). Everything is in this file; the\n"
        "% bibliography below is written to references.bib during the first run.\n"
        "%\n"
        "% Generated by report/build_single.py from report/main.tex and the committed run\n"
        "% records. Edit main.tex in the repository and rebuild; do not edit this file.\n"
    )
    single = (
        header
        + "\\begin{filecontents*}[overwrite]{references.bib}\n"
        + bib
        + "\n\\end{filecontents*}\n\n"
        + tex
    )
    out = HERE / "main_single.tex"
    out.write_text(single, encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)} ({len(single.splitlines())} lines)")


if __name__ == "__main__":
    main()
