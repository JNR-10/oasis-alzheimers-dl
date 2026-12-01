# Project Journal: Preprocessing → Training Transition

A narrative record of what led up to the real-data preprocessing run, what happened
during it, and where the project stands now. This is context for whoever picks up the
project (including future-us writing the final report) — not a replacement for
`docs/adr/`, `docs/protocol/`, or git history, which remain the authoritative record of
decisions and code. Dates are taken from commit timestamps where available.

---

## 1. Before preprocessing

By late November 2026 the project had, per `docs/protocol/implementation-plan.md`'s
week-by-week plan:
- All three model arms (B1 baseline, PA longitudinal, PB anatomy-auxiliary) implemented
  and exercised green on a **synthetic** cohort — the pipeline proven end to end before
  any real data touched it.
- The encoder question settled (ADR-0011: pretrained ViT, not a randomly-initialized
  ResNet, to avoid confounding ablation 1 with a capacity difference).
- The cohort frozen from OASIS-3 metadata, labels assigned under ADR-0004 (180-day
  MRI-to-CDR rule), partitions drawn once per ADR-0001.
- A resumable preprocessing pipeline merged (`d234e79`, 2026-11-29 09:19 PST) with
  stage-level checkpointing (ADR-0012 accepted the within-subject-then-template
  registration target).
- Training/tuning sweep infrastructure (`make tune`, `make final`, `make evaluate-final`,
  `make report`, `make figures`) merged to `main` the same day (`addfce5`, 2026-11-29
  14:25 PST), ahead of real preprocessed data being ready — built and tested against the
  synthetic cohort, waiting on real data to be unblocked.

At this point the plan was blocked on exactly one thing: preprocessing the full 994-
session real cohort correctly. Nothing downstream (training, ablations, report) could
start on real numbers until that was done and trusted.

---

## 2. During preprocessing

### The bug
The first full preprocessing pass was visually QC'd (not just checked for "stage
reported success") and one subject's every visit came out rotated; an automated outline
check then flagged about 30% of the first 74 sessions. Root cause: the rigid registration
started from the centre of the image box rather than the head, and its optimizer took
steps in radians and millimetres as if they were one unit, so heads sitting off-centre
in their field of view could land in a wrong alignment. No stage-level check caught it
because every stage still reported success. Details in `docs/failure-analysis.md` §1.1.

A second, independent issue surfaced from the same investigation: some raw scans have
unusable or missing orientation headers, or other geometry anomalies, that no
registration algorithm can fix regardless of how correct it is — these needed to be
rejected at the `orient` stage, not silently registered badly.

### The fix and review
- Branch `mohit/fix-registration-scale-and-header-check`:
  `593c2c3` (2026-11-29 16:36 PST) — scale fix + headerless-scan rejection;
  `bdedc10` (2026-11-29 19:58 PST) — rewrote the regression test to actually catch the
  bug, plus rejecting two more anomalous files (2D-shape / thick-slice scans).
- Followed Jainil's pre-restart test plan (pilot on 15 subjects, visual QC, crash and
  resume test). Nirupam's review checklist was sent, but no review was recorded on the
  PR; JNR-10 merged it.
- Merged to `main` as `c055375` (2026-11-29 20:01 PST), PR #43.
- `PIPELINE_VERSION` bumped to `0.1.2+registration-scale-fix` so no output could mix
  pre-fix and post-fix versions in one cohort.

### The restart
Because `StageCheckpoints` deliberately raises rather than silently recomputing on any
pipeline-version mismatch (by design — see AGENTS.md reproducibility stance), the old
buggy output had to be moved aside (not deleted — kept until the new run was verified)
before a clean restart:
- Pulled `main` at `c055375`.
- Old `preprocessed/` renamed to `preprocessed_buggy_v0.1.1_discarded/`.
- Cohort manifest restored from its pre-run backup (`oasis3_cohort.csv.bak` — verified
  to differ from the dirty live manifest only in `scan_path`, never in
  `exclusion_reason`, before trusting it).
- The header-check count before launching came to 70, not the 71 the PR comment said to
  expect (69 without orientation, one 2D slice, one 12 mm scan). The run went ahead on the
  explanation that the 2D slice and the 12 mm scan are one file; that is not yet shown
  (see `docs/failure-analysis.md` §1.2).

### The run
- Started 2026-11-30 ~04:38 UTC (run folder `20261130T043852Z`), checked about every
  45 completed sessions.
- Completed 2026-11-30: **924 / 994 sessions succeeded, 70 excluded** (all for
  header-validity reasons), 0 skipped for missing raw data.
- Old buggy output deleted afterward (9.84 GB freed) once the new run was confirmed good.
- Local backup mirrored to a second drive via `robocopy` (exit code 3 — files-copied +
  extras-present, both success codes, not a failure despite how some tooling labels
  robocopy's exit codes).
- A zip of the final outputs and manifests (715 MB, no checkpoints) was built for team
  handoff and kept in the repo's gitignored `donotcheckin/` folder. Any transfer of it
  is recorded in `docs/data/access-log.md`, and only to people with their own OASIS-3
  approval (Data Use Agreement clause 3).

---

## 3. Training (Part 2)

With preprocessing confirmed correct and complete, the project moved to training the
three arms on real data with the sweep (`configs/sweep.yaml`).

### A second real bug, caught immediately on real data
`partition_assignment()` (`src/oasis_dl/cli/_common.py`) crashed on the real manifest:
a sampled-out row's `partition` column is blank, which pandas reads back as `NaN`, not
an empty string, and `str(float("nan"))` is the non-empty string `"nan"`, which reached
`Partition("nan")` and raised. The synthetic fixtures never included such a row.
- Fixed in `601e804` with a regression test (PR #44). Every training and evaluation run
  recorded this commit, so it was merged into `main` unchanged to keep the run records
  traceable (ADR-0008).

### PB blocked, then unblocked (2026-12-01)
PB's first tuning candidate exited at startup: its anatomy-target sidecar did not exist,
because the FreeSurfer spreadsheet `build_anatomy` needs was not on the training
machine. The sweep refuses to start any final runs until every arm has finished tuning,
so this blocked ablation 1's final runs too. The spreadsheet was copied from the team's
shared Drive into `$OASIS_ROOT` and `build_anatomy` produced targets for 544 training
sessions. Details in `docs/failure-analysis.md` §4.3.

### The sweep
- Tuning: three settings per arm on seed 42, chosen on validation ROC-AUC
  (`experiments/tuning/selection.json`). B1 chose learning rate 3e-4, PA 1e-4, and PB
  λ = 0.3 at PA's learning rate. B1 and PB chose the edge of their grid
  (`docs/failure-analysis.md` §4.1).
- Final runs: each arm's chosen setting on seeds 1, 2 and 3, all from commit `601e804`
  with a clean checkout.
- Test: `make evaluate-final` read the test partition once per final run, with the
  threshold from validation and 1000 bootstrap resamples over test subjects.
- Run records for all 18 runs are in `experiments/` (PR #46). The results table and
  figures are generated from them with `make report` and `make figures`; the figures
  also need each run's `artifacts/test_predictions.csv`, which stays on the training
  machine because it holds subject IDs.

### Outcome
Both ablations fail their pre-registered criteria: neither gap is larger than the
spread across seeds, so both are reported as **no detectable difference**, and as
underpowered at about 60 test subjects (protocol amendment 2026-11-22). See
`docs/failure-analysis.md` §3 for how to read the generated table: its across-seed
interval is the min–max of three seeds, not a confidence interval.

### What's next
1. Write the report sections (Methodology, Experiments, Section 5) from the generated
   table and figures, using `docs/failure-analysis.md` as source material.
2. Finish the to-do list at the end of `docs/failure-analysis.md` (70 vs 71 breakdown,
   selection-bias check, detectable effect size).

See [`docs/failure-analysis.md`](failure-analysis.md) for the failure/ablation/
limitations log that feeds the final report's Section 5, kept separate from this
narrative journal.
