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
A pilot run on real data was visually QC'd (not just checked for "stage reported
success") and one subject's every visit came out rotated. Root cause: the rigid
registration's optimizer (`RegularStepGradientDescent`) was never given per-parameter
scaling, so rotation (radians) and translation (mm) were optimized on incompatible step
sizes — rotation was effectively never corrected, and no stage-level check caught it
because every stage still reported success on malformed output.

A second, independent issue surfaced from the same investigation: some raw scans have
unusable or missing orientation headers, or other geometry anomalies, that no
registration algorithm can fix regardless of how correct it is — these needed to be
rejected at the `orient` stage, not silently registered badly.

### The fix and review
- Branch `mohit/fix-registration-scale-and-header-check`:
  `593c2c3` (2026-11-29 16:36 PST) — scale fix + headerless-scan rejection;
  `bdedc10` (2026-11-29 19:58 PST) — rewrote the regression test to actually catch the
  bug, plus rejecting two more anomalous files (2D-shape / thick-slice scans).
- Went through the team's PR review process (Jainil's test plan, Nirupam's review
  checklist). One discrepancy surfaced and was resolved before proceeding: an internal
  header scan had over-counted exclusions as 71 instead of 70 (one file,
  one file had been flagged twice — once for 2D shape, once for odd voxel
  size — it's one file with both properties). Confirmed 70 before restarting.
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
- Verified the header check rejected exactly 70 sessions before launching the full run.

### The run
- Started 2026-11-30 ~04:38 UTC (run folder `20261130T043852Z`), monitored at the
  user's request every 45 completed sessions via a self-pacing check loop (not a fixed
  time interval — the run's actual pace varied).
- Completed 2026-11-30: **924 / 994 sessions succeeded, 70 excluded** (all for
  header-validity reasons), 0 skipped for missing raw data.
- Old buggy output deleted afterward (9.84 GB freed) once the new run was confirmed good.
- Local backup mirrored to a second drive via `robocopy` (exit code 3 — files-copied +
  extras-present, both success codes, not a failure despite how some tooling labels
  robocopy's exit codes).
- A compliance-reviewed handoff zip (`donotcheckin/oasis3_preprocess_handoff_FINAL_924of994.zip`,
  715 MB — final `.nii.gz` outputs + manifests only, no checkpoints) built for team
  handoff, kept inside the repo's gitignored `donotcheckin/` directory per the OASIS DUA
  (recipient scope: project team only).

---

## 3. Now: training (Part 2)

With preprocessing confirmed correct and complete, the project moved to the step the
plan had explicitly blocked until this point: training the three arms on real data.

### A second real bug, caught immediately on real data
`partition_assignment()` (`src/oasis_dl/cli/_common.py`) crashed on the real manifest:
a sampled-out row's `partition` column is blank, which pandas reads back as `NaN`, not
an empty string — `str(float("nan"))` is the non-empty string `"nan"`, which reached
`Partition("nan")` and raised. This never showed up against the synthetic cohort because
the synthetic fixtures didn't happen to include a sampled-out row shaped that way.
- Fixed by skipping `NaN` partitions explicitly before the `str()` conversion, with a
  regression test (`tests/unit/test_cli_common.py`) added.
- Committed `601e804` (2026-11-30 22:41 PST) on branch
  `mohit/fix-partition-assignment-nan`, pushed — **no PR opened yet** (team convention
  per Nirupam: everything goes through a PR, including this).

### Sweep status as of now (2026-12-01, ~02:00 PST)
Tuning (`configs/sweep.yaml`, tuning seed 42) is complete for all three arms:
- **B1 (baseline)**: learning rates {3e-5, 1e-4, 3e-4} → validation ROC-AUC
  {0.608, 0.613, **0.659**}. Winner: 3e-4.
- **PA (longitudinal)**: learning rates {3e-5, 1e-4, 3e-4} → validation ROC-AUC
  {0.606, **0.662**, 0.641}. Winner: 1e-4.
- **PB (anatomy-auxiliary)**: `anatomy_weight` {0.03, 0.1, 0.3} (at PA's winning
  learning rate) → validation ROC-AUC {0.632, 0.634, **0.636**}. Winner: 0.3.
- No errors in training logs; one expected, documented `UserWarning` about
  `brainiac_vit_b`'s pretraining-corpus overlap (ADR-0011) on every run.

`make final` completed all 9 runs (3 arms × seeds 1/2/3) by ~03:36 PST. `make
evaluate-final --tuning-complete` then read the test partition once per run (bootstrap,
1000 resamples) — the first and only time the test set was touched. Seed-averaged test
ROC-AUC with across-seed 95% CI:

| Arm | test ROC-AUC | 95% CI |
|---|---|---|
| B1 (baseline) | 0.689 | [0.657, 0.722] |
| PA (longitudinal) | 0.725 | [0.699, 0.754] |
| PB (anatomy) | 0.710 | [0.691, 0.743] |

**Ablation 1 (B1 vs. PA): no detectable difference.** PA trends higher, but the
intervals overlap — per the protocol's own pre-registered rule, this is reported as
underpowered at this sample size (60 test subjects), not as a confirmed finding either
way.

**Ablation 2 (PA vs. PB): fails.** PB's point estimate is lower than PA's, with
heavily overlapping intervals — the anatomy-supervision auxiliary objective did not
improve the representation at the tested λ (0.3).

`make report` and `make figures` both ran cleanly afterward
(`results/tables/results.{csv,md}`, `results/figures/*.png`). Full writeup in
`docs/failure-analysis.md` §3 and §4.3.

### Blocked (2026-12-01): PB needs a FreeSurfer spreadsheet this machine doesn't have
The sweep ran unattended overnight; B1 and PA finished tuning cleanly, but PB's first
candidate never got past its startup log line and the process had exited by the time
anyone checked. Re-running surfaced the real cause: PB needs an anatomy-target sidecar
(`build_anatomy`), which in turn needs the OASIS-3 FreeSurfer volumetric-measures
spreadsheet — and that file was never copied onto this machine's `OASIS_ROOT`
(`C:\Users\anushka\oasis3_data\oasis3_preprocess_994`), only the raw MRI preprocess
pack was. `docs/data/access-log.md` shows this spreadsheet *was* available back on
2026-11-25 (912+ matched sessions), evidently on a different machine/extraction.

This blocked more than PB: `oasis_dl.cli.sweep final` refuses to start *any* arm's
final-seed runs until every arm (B1, PA, PB) has finished tuning, so ablation 1's
final-seed/test-evaluation result was blocked on this too, not just ablation 2.

**Resolved same day.** The file was found in the team's shared Google Drive
(`CMPE-258-Project-Data` folder → `OASIS3_data_files_full_set/...`), copied into place
under `$OASIS_ROOT`, and `build_anatomy` ran cleanly (544 training sessions with
targets, direction sanity check passed). PB's tuning is now running. See
`docs/failure-analysis.md` §4.5 for the full root-cause writeup.

### What's next
1. ~~PB tuning~~ — done.
2. ~~Final-seed runs (9 total)~~ — done.
3. ~~`make evaluate-final`~~ — done; both ablations answered (see table above).
4. ~~`make report` / `make figures`~~ — done.
5. Open the PR for `mohit/fix-partition-assignment-nan` (outstanding — not yet done).
6. Write up the actual report sections (Methodology, Experiments, and especially
   Section 5 Failure Analysis) using `docs/failure-analysis.md` as source material —
   the pipeline's experimental work is now complete; what remains is writing.

See [`docs/failure-analysis.md`](failure-analysis.md) for the failure/ablation/
limitations log that feeds the final report's Section 5, kept separate from this
narrative journal.
