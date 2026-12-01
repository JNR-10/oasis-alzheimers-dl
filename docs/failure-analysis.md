# Failure Analysis, Negative Results & Limitations (working log)

Running notes for final-report Section 5. Add an entry as soon as something fails, a
hypothesis doesn't pan out, or a limitation becomes concrete — don't wait until the end
to reconstruct this from memory. Each entry: what we tried, what happened, root cause
(if known), and what it implies for the report. Keep entries factual; save interpretation
for the report draft itself.

---

## 1. Preprocessing pipeline failures

### 1.1 Registration silently rotated volumes despite reporting success
- **What happened**: Visual QC on the pilot run caught a subject whose every visit came
  out rotated, even though every pipeline stage reported success and no checkpoint or
  log flagged anything.
- **Root cause**: `SetOptimizerAsRegularStepGradientDescent` in `_rigid_transform` was
  used without per-parameter scaling, so rotation and translation parameters (radians
  vs. mm) were optimized on incompatible step sizes — the optimizer effectively ignored
  rotation.
- **Fix**: `SetOptimizerScalesFromPhysicalShift()` + switching the initializer to
  `CenteredTransformInitializerFilter.MOMENTS`. Validated on real data including the
  previously-broken subject and its full within-subject visit chain.
- **Report framing**: a textbook case of a pipeline stage reporting "success" while
  silently producing wrong output — worth a figure (before/after registration overlay)
  and a sentence on why automated QC (Dice-consensus outline score) under-caught it at
  high contamination rates (the consensus itself gets diluted; see 1.3).
- **Negative result**: an earlier attempt to fix convergence by adding a multi-resolution
  registration pyramid broke 8 existing tests and wasn't the actual root cause — reverted.
  Worth one line in the report as a dead end that was ruled out.

### 1.2 Unusable scan headers — no registration algorithm can fix missing orientation
- **What happened**: Some raw scans have `qform_code`/`sform_code` both 0 (no
  orientation claim at all), or other geometry anomalies (non-3D shape, degenerate voxel
  size/extent). No amount of registration tuning corrects these — the input itself lacks
  the information needed.
- **Fix**: added a header-validity check (`raw_scan_problem`) at the `orient` stage that
  fails fast with a specific reason, rather than letting a bad header propagate into a
  silently-wrong registration.
- **Scale**: 70 of 994 sessions excluded this way (confirmed count — an earlier internal
  scan over-counted to 71 by flagging one file's "2D shape" and "odd voxel size" as two
  separate findings when they were the same file, exhibiting both anomalies at once).
- **Report framing**: a concrete limitation of the dataset itself (not the method) —
  ~7% of OASIS-3 sessions are unusable at the header level regardless of algorithm
  choice. Relevant to "limitations" as well as failure analysis.

### 1.3 Automated outline-consensus QC under-detects at high contamination rates
- **What happened**: the Dice-consensus outline-score method used to flag misregistered
  volumes automatically works well at low contamination rates, but as more of the cohort
  is actually misregistered, the "consensus" outline itself shifts toward the wrong
  answer, weakening the signal.
- **Implication**: automated QC was a useful triage tool, not a substitute for the visual
  spot-check that actually caught 1.1. Worth a sentence in Methodology or Limitations on
  why both layers were kept.

### 1.4 Final preprocessing yield
- **Result**: 924 / 994 sessions (93.0%) succeeded; 70 excluded for header-validity
  reasons (1.2); 0 skipped for missing raw data.
- **Report framing**: state this plainly in Experiments (dataset section) — it's a
  result, not a failure, but the 7% loss and its single root cause belongs next to the
  cohort definition table.

---

## 2. Engineering / infrastructure negative results (not methodological, but worth a line)

### 2.1 HD-BET accidentally invoked in "dev" test paths
- **What happened**: tests that intended to use a cheap synthetic skull-strip (Otsu
  thresholding) instead triggered the real HD-BET model, because `_stage_brain_extract`
  always tries real HD-BET first and only one of two config-construction paths
  (`registration_study.py`) forwarded `brain_extraction` from the caller's config.
- **Fix**: explicit `brain_extraction="otsu"` in all affected test configs, plus fixing
  the config-propagation gap. Not a methodology issue — omit from the report, or at most
  one footnote under "engineering lessons" if the report wants that kind of detail.

### 2.2 Checkpoint reuse is deliberately non-silent
- **Design note, not a failure**: `StageCheckpoints` validates via content hash and
  *raises* rather than silently recomputing on any mismatch (code change, config change,
  library version change). This is why a pipeline fix always requires a full restart
  from a clean `preprocessed/` directory. Worth a sentence in Methodology under
  reproducibility/engineering design choices, not Section 5.

---

## 3. Ablation studies — status

Per [`docs/protocol/README.md`](protocol/README.md), the project has exactly two core
ablations; everything else is secondary. Tracking both here as they complete, including
the tuning step each depends on.

### Ablation 1 — does longitudinal information help? (B1 vs. PA)
- **Status: ANSWERED (2026-12-01).** Test-set, seed-averaged (seeds 1/2/3), 60 test
  subjects / 192 visits, across-seed interval:
  - B1: test ROC-AUC **0.689** [0.657, 0.722]
  - PA: test ROC-AUC **0.725** [0.699, 0.754]
- PA's point estimate is higher, and per-subject ROC-AUC shows a similar pattern
  (B1 0.728 [0.671, 0.787] vs. PA 0.772 [0.762, 0.789]). But the two intervals
  **overlap** (B1's upper bound 0.722 sits inside PA's interval, and PA's lower bound
  0.699 sits inside B1's). Per the protocol's own pre-registered rule — "a gap smaller
  than the spread across seeds is reported as no detectable difference" — **this is a
  null result, not a confirmed win for longitudinal modeling.**
- Per protocol, a null here must be reported as **underpowered** (only 60 test
  subjects → wide bootstrap intervals), not as evidence that longitudinal information
  doesn't help. The honest statement for the report: PA trended higher than B1 on every
  seed-averaged metric we looked at, but the effect is not distinguishable from
  run-to-run noise at this sample size — exactly the outcome the protocol flagged as
  possible in advance.

### Ablation 2 — does anatomy supervision help? (PA vs. PB)
- **Status: ANSWERED (2026-12-01) — ablation 2 fails.** Test-set, seed-averaged,
  across-seed interval:
  - PA: test ROC-AUC **0.725** [0.699, 0.754]
  - PB: test ROC-AUC **0.710** [0.691, 0.743]
- PB's point estimate is *lower* than PA's, not higher, and the intervals overlap
  heavily. Per the protocol's pre-registered falsification rule — "ablation 2 fails if
  PB does not exceed PA by the same standard" — **this falls squarely in that case.**
  Report as: the anatomy-supervision auxiliary objective did not improve the
  representation at the tested λ (0.3), at this cohort size.
- Same underpowered caveat as ablation 1 applies (60 test subjects). This result is a
  clean negative, not an error — and per `docs/protocol/README.md`, "the ablations are
  designed to be informative when they come back negative." Worth a full paragraph in
  Section 5, not just a table row: PB added an auxiliary FreeSurfer-volume-prediction
  loss and it did not help classification on this held-out set, at the one λ tested.

---

## 4. Training: negative results (to fill in as the sweep progresses)

### 4.1 B1 (baseline) learning-rate sensitivity
- Tuned over {3e-5, 1e-4, 3e-4}. Validation ROC-AUC: 0.608, 0.613, **0.659** (winner).
- Monotonically increasing with learning rate across the tried range — worth checking in
  the report whether an even higher LR was worth a follow-up trial, or whether 60 epochs
  / early stopping at patience 15 caps out before a higher LR would overfit. Flag as an
  open question for the ablation section, not yet a negative result.

### 4.2 PA (longitudinal) learning-rate sensitivity
- Tuned over {3e-5, 1e-4, 3e-4}. Validation ROC-AUC: 0.606, **0.662** (winner), 0.641.
- Unlike B1, PA peaks at the *middle* learning rate rather than the highest tried —
  worth noting as a genuine (mild) negative result if the report wants to claim "longer
  temporal context trains the same way as single-scan"; it doesn't, and that's a one-line
  methodological finding (longitudinal attention head needs a lower LR than the
  single-scan baseline before it degrades).

### 4.3 PB (anatomy-auxiliary) tuning and final results
- Tuned over `anatomy_weight` in {0.03, 0.1, 0.3} at PA's winning learning rate
  (1e-4). Validation ROC-AUC: 0.632, 0.634, **0.636** (winner: 0.3).
- The spread across the three λ values at tuning time was already small (0.632–0.636)
  — a preview of the eventual null result: see §3 (ablation 2) for the final test-set
  numbers (PB 0.710 vs. PA 0.725, overlapping CIs, ablation 2 fails per protocol).

### 4.5 PB blocked: anatomy-target sidecar can't be built on this machine
- **What happened**: the sweep ran unattended overnight. B1 and PA finished tuning
  cleanly. PB's first candidate started (logged "training proposed_b_anatomy...") but
  never progressed past that line and left no `history.csv` or checkpoint — the
  process had exited. Re-running `make tune` reproduced the same failure immediately
  and surfaced the real error:
  `FileNotFoundError: anatomy sidecar not found at .../manifests/anatomy_targets_train.json`.
- **Root cause**: `build_anatomy` (which creates that sidecar) was never run on this
  machine. It in turn requires the OASIS-3 FreeSurfer volumetric-measures spreadsheet
  at `$OASIS_ROOT/OASIS3_data_files_full_set/scans/FS-Freesurfer_output/resources/csv/
  files/OASIS3_Freesurfer_output.csv`, which does not exist under
  `OASIS_ROOT=C:\Users\anushka\oasis3_data\oasis3_preprocess_994` (confirmed: not
  found anywhere else on this machine's C: or D: drives either).
- **Context**: `docs/data/access-log.md` records that a FreeSurfer spreadsheet *was*
  restored from a supplied archive back on 2026-11-25, with 912 (later noted as 2,677)
  sessions matched — but that was evidently on a different machine, or a different
  extraction, than the 994-session preprocess pack this machine's `OASIS_ROOT` points
  at. The MRI-only preprocess pack used for the real registration/orientation run never
  included this derivative file.
- **Blast radius**: this blocks PB's tuning entirely, and because
  `oasis_dl.cli.sweep final` refuses to start any arm's final-seed runs until *all*
  arms (B1, PA, PB) have finished tuning, it also currently blocks B1 and PA's
  final-seed runs — i.e., ablation 1's reportable result is blocked on this too, not
  just ablation 2.
- **Not a negative result** — it was a missing-data blocker, not a code defect.
  **Resolved 2026-12-01**: the spreadsheet was located in the team's shared Drive
  (`CMPE-258-Project-Data/OASIS3_data_files_full_set/...`), copied to
  `$OASIS_ROOT/OASIS3_data_files_full_set/scans/FS-Freesurfer_output/resources/csv/
  files/OASIS3_Freesurfer_output.csv`, and `build_anatomy` ran cleanly (544 sessions
  with targets). Still worth a line in Limitations, since it's a real example of a
  derivative data product not travelling with the raw-scan handoff package by default.

### 4.6 Pretraining-corpus overlap caveat (ADR-0011)
- `brainiac_vit_b` backbone's pretraining corpus has known overlap with part of the
  evaluation cohort (flagged via a `UserWarning` surfaced in every training run). Per
  ADR-0011 this doesn't invalidate arm-to-arm comparisons (same backbone, same overlap,
  on all three arms) but it does mean absolute ROC-AUC numbers should not be compared to
  external literature baselines without caveating this. This is a limitation to state
  explicitly in Section 5, not bury in an appendix — it's exactly the kind of thing a
  reviewer will ask about if unstated.

---

## 5. Limitations (cumulative, for Section 5 / Conclusion)

- **Dataset size after exclusions**: 924/994 sessions; single-site (OASIS-3) only — no
  external validation cohort tested yet.
- **Compute**: single-GPU local training; batch size 4 with gradient accumulation ×4 —
  worth stating as a practical constraint on how large a model/backbone was explorable.
- **Pretraining overlap caveat** (3.4) limits literature comparability of absolute
  metrics.
- **Header-validity exclusions** (1.2) are not random — worth a sentence on whether
  excluded sessions skew the remaining cohort (e.g., toward particular scanners/sites/
  years), which would be a selection-bias limitation. *(Not yet checked — add as a to-do
  if the report needs it.)*
- **Derivative data products don't automatically travel with a raw-scan handoff
  package** (4.5) — the FreeSurfer spreadsheet PB's anatomy supervision depends on had
  to be sourced separately from the MRI preprocessing pack, and as of this writing is
  missing on the machine running training. Worth a sentence on pipeline/engineering
  reproducibility if it recurs for other derivatives.

---

## To-do before report writing
- [ ] Check whether header-validity exclusions correlate with any cohort covariate
  (age, diagnosis, site) — selection-bias check for the Limitations section.
- [ ] Fill in PB tuning, final-seed (×3 per arm), and test-set evaluation results above.
- [ ] Pull 2-3 qualitative visualization examples (registration before/after, a
  correctly vs. incorrectly classified case) for Section 4/5 figures.
- [ ] Decide whether the multi-resolution-pyramid dead end (1.1) is worth a sentence in
  the report or stays in this log only.
