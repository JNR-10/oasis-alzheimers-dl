# Failure Analysis, Negative Results & Limitations (working log)

Running notes for final-report Section 5. Add an entry as soon as something fails, a
hypothesis doesn't pan out, or a limitation becomes concrete — don't wait until the end
to reconstruct this from memory. Each entry: what we tried, what happened, root cause
(if known), and what it implies for the report. Keep entries factual; save interpretation
for the report draft itself.

Result numbers are not typed here (AGENTS.md: results tables are generated from recorded
runs, never typed). They come from `make report` and `make figures`, which read the run
records under `experiments/final/`. This log says where to look and how to read them.

---

## 1. Preprocessing pipeline failures

### 1.1 Registration silently rotated volumes despite reporting success
- **What happened**: Visual QC on the first full preprocessing pass caught a subject
  whose every visit came out rotated, even though every pipeline stage reported success
  and no checkpoint or log flagged anything. An automated outline check then flagged
  about 30% of the first 74 sessions.
- **Root cause**: `_rigid_transform` started from the centre of the image box
  (`CenteredTransformInitializerFilter.GEOMETRY`) rather than the centre of the head,
  and its optimizer took steps in radians and millimetres as if they were one unit. Real
  scans place the head off-centre in a larger field of view, with the neck below it.
  From a starting point that far off, the optimizer can land in a wrong alignment. The
  regression test `test_registration_aligns_a_head_off_centre_in_its_field_of_view`
  reproduces this: the old code ends far from the template, the fixed code aligns it.
  On a synthetic head centred in its image, the old code recovered rotations of up to
  30° correctly, so the starting point mattered more than the step sizes.
- **Fix**: the `MOMENTS` initializer (centre of the head's intensity) plus
  `SetOptimizerScalesFromPhysicalShift()` (PR #43). Validated on real data, including
  the previously rotated subject and its full within-subject visit chain.
- **Within-subject reference amplifies it**: each subject's first successful visit is
  its reference (ADR-0012), so a wrongly aligned reference carries every later visit
  of that subject with it.
- **Report framing**: a pipeline stage reporting "success" while producing wrong output.
  Worth a figure (before/after registration overlay) and a sentence on why the automated
  outline score under-caught it at high contamination rates (see 1.3).
- **Dead end**: adding a coarse-to-fine registration pyramid broke 8 existing tests on
  small synthetic volumes and was not needed for the fix; dropped.
- **ADR-0012 caveat**: the registration-target comparison ran on the old registration;
  see the note in ADR-0012.

### 1.2 Unusable raw scans — no registration can fix missing orientation
- **What happened**: some raw scans have `qform_code` and `sform_code` both 0 (no
  orientation claim at all); a header scan before the full run also reported one single
  2D slice and one scan with 12 mm slices.
- **Fix**: `raw_scan_problem` fails these at the `orient` stage with a specific reason
  (cohort-definition rule 4a), rather than letting them become plausible-looking but
  wrong volumes.
- **Scale**: the full run rejected **70** of 994 sessions at this stage. The pre-run
  header scan reported 71 (69 without orientation, plus the two anomalies above).
  **Confirmed from the run's `stage_results.jsonl`** (counted by `orient`-stage failure
  message): 69 "no orientation in header", 1 "voxel size ... coarser than 3.0 mm". The
  2D-slice and 12 mm-voxel anomalies are the same file — it is rejected once, for its
  voxel size, which is exactly the explanation the earlier draft of this doc could not
  yet show. `docs/data/cohort-definition.md` rule 4a updated to match.
- **Report framing**: a limitation of the data, not the method. About 7% of this
  project's 994 sampled sessions are unusable from their headers alone, whatever the
  algorithm. Not a claim about OASIS-3 as a whole.

### 1.3 Automated outline-consensus QC under-detects at high contamination rates
- **What happened**: the outline score compares each brain's mask with the average mask
  of all outputs. When many outputs are misaligned, the average itself shifts, so the
  score weakens: the visually rotated subject scored only mid-pack.
- **Implication**: automated QC was a useful triage tool, not a substitute for the visual
  spot-check that actually caught 1.1. Worth a sentence in Methodology or Limitations on
  why both layers were kept.

### 1.4 Final preprocessing yield
- **Result**: 924 / 994 sessions succeeded; 70 failed at the `orient` stage (1.2);
  0 skipped for missing raw data.
- **Report framing**: state this plainly in the dataset section, next to the cohort
  definition table.

---

## 2. Engineering / infrastructure notes (not methodological)

### 2.1 HD-BET invoked in tests meant to use the cheap fallback
- **What happened**: tests that intended the Otsu skull-strip fallback triggered the real
  HD-BET model, because `_stage_brain_extract` always tries HD-BET first and
  `registration_study.py` did not forward `brain_extraction` from the caller's config.
- **Fix**: explicit `brain_extraction="otsu"` in the affected test configs, plus the
  config-propagation fix. Not a methodology issue; at most a footnote.

### 2.2 Checkpoint reuse is deliberately non-silent
- **Design note**: `StageCheckpoints` validates by content hash and *raises* rather than
  silently recomputing on any mismatch (code, config, template). This is why a pipeline
  fix requires a full restart from an empty `preprocessed/` folder. Worth a sentence in
  Methodology under reproducibility.

---

## 3. Ablation studies — outcome

Per [`docs/protocol/README.md`](protocol/README.md) there are two core ablations. Both
were run on seeds 1, 2 and 3 (protocol amendment 2026-11-29), and the test partition was
read once per final run after tuning. The numbers are in the generated table
(`make report` → `results/tables/results.md`) and figures (`make figures`).

**How to read the generated table.** With three seeds, `interval_kind` is
`across-seed`: `interval_low` and `interval_high` are the lowest and highest of the
three seeds, *not* a confidence interval. The 95% bootstrap intervals over test
subjects are per run, in each run's `results.json`, and are much wider than the
across-seed range. The report must name which interval it shows (evaluation.md).

### Ablation 1 — does longitudinal information help? (B1 vs. PA)
- PA's mean test ROC-AUC is above B1's, but the gap is smaller than the spread across
  seeds. Under the pre-registered rule ("Ablation 1 fails if PA does not exceed B1 on
  ROC-AUC beyond run-to-run spread"), **ablation 1 fails: no detectable difference.**
- Per the 2026-11-22 amendment, this is reported as **underpowered**, not as evidence
  that longitudinal information does not help, and "the report says which effects it
  could not have detected". With about 60 test subjects the test set can only detect
  large gaps; section 3.1 says how large.

### Ablation 2 — does anatomy supervision help? (PA vs. PB)
- PB's mean test ROC-AUC is not above PA's, and the difference is smaller than the
  spread across seeds. Under the pre-registered rule ("Ablation 2 fails if PB does not
  exceed PA by the same standard"), **ablation 2 fails: no detectable difference.**
- Reported, as the protocol says, as: the auxiliary objective did not improve the
  representation at the tested λ. The same underpowered caveat applies as for
  ablation 1. Both ablations are in the same situation; neither is a stronger negative
  than the other.

### 3.1 Detectable effect size (paired, subject-cluster bootstrap)
Per-run intervals in `results.json` bootstrap each model's own ROC-AUC independently,
so they cannot be subtracted to get an interval on the *difference*. To say how big a
gap this test set could have detected, each pair of same-seed runs is compared
directly: predictions paired row by row (both runs read the same frozen manifest, and
the command refuses unless both list the same subjects and labels in the same order;
the predictions file has no session column, so this is the strongest check it can
make), test
subjects resampled with replacement 1000 times (seed 0, all of a subject's visits
moved together, both models scored on each draw), and ROC-AUC(second) − ROC-AUC(first)
computed on each draw.

The numbers come from `make compare` (`python -m oasis_dl.cli.compare`), which writes
`experiments/final/paired_differences.md` and `.csv`: per seed, the difference, its 95%
interval, and the smallest difference the test set would find with 80% power
("detectable"), plus the mean difference over seeds. "Detectable" counts test-sampling
variance only, not how much results move between training seeds, so it is a lower
bound on the gap the pre-registered "beyond run-to-run spread" rule could detect. It reads each run's
`artifacts/test_predictions.csv`, which exists only on the training machine, so it must
be run there and its output committed **before the data is deleted**. The output holds
numbers only. **Committed 2026-12-01**: `experiments/final/paired_differences.{csv,md}`.
(A first scratch analysis by the same procedure is in the PR that added this section;
this generated table supersedes it. The point differences match it exactly; the
intervals agree within about 0.013, as expected from different random draws.)

**How to read it.** The 2026-11-22 amendment: "a null is only informative here if the
interval excludes effects large enough to matter, and the report says which effects it
could not have detected." So the report states, from the intervals, which differences
the test set rules out and which it cannot, with "detectable" as the one-number summary.
The protocol fixes no threshold for an effect "large enough to matter"; the report
must not invent one after seeing the numbers, only state the intervals. Do not single
out one seed whose interval excludes 0: with six intervals at 95%, one excluding 0 by
chance alone is unsurprising, and the pre-registered rule judges the gap against the
spread across seeds, not one seed.

---

## 4. Training notes

### 4.1 Tuning used one seed, and two arms chose the edge of their grid
- Each arm tried three settings on seed 42 (`experiments/tuning/selection.json`).
  B1 chose the **highest** learning rate tried (3e-4), and PB chose the **highest** λ
  tried (0.3). A best value at the edge of a grid means a better setting may lie beyond
  it, so B1 and PB may be under-tuned relative to PA, whose learning rate was the middle
  value. This could favour PA in ablation 1 and disfavour PB in ablation 2; the report
  should say so.
- The grid is not widened now: the test partition has been read, and `configs/sweep.yaml`
  says "a grid widened after seeing results is a second search".
- With one tuning seed, differences between candidates are within run-to-run noise.
  They support no claim about which learning rate an architecture "needs".

### 4.2 Several runs stopped improving almost immediately
- In `history.csv`, two of PB's three tuning candidates (λ = 0.03 and 0.1) reached their
  best validation ROC-AUC at epoch 0, and one PA final run (seed 3) also peaked at
  epoch 0. Several other runs peaked within the first few epochs. Early stopping then
  ended them 15 epochs later.
- Implication: on this cohort the models learn little beyond what the pretrained encoder
  gives at the start, so PB's λ ranking at tuning is noise, and the absolute ROC-AUC
  values should be read with that in mind. Worth a sentence in Section 5 and a
  validation-curve figure (`make figures` → `validation_curves.png`).

### 4.3 PB blocked: anatomy-target sidecar missing on the training machine (resolved)
- **What happened**: PB's first tuning candidate exited at startup with
  `FileNotFoundError: anatomy sidecar not found at
  $OASIS_ROOT/manifests/anatomy_targets_train.json`.
- **Root cause**: `build_anatomy` had never run on the training machine, and it needs
  the OASIS-3 FreeSurfer volumetric spreadsheet, which the MRI preprocessing package did
  not include.
- **Blast radius**: `sweep final` refuses to start any arm's final runs until every arm
  has finished tuning, so this blocked ablation 1's final runs too.
- **Resolved 2026-12-01**: the spreadsheet was copied from the team's shared Drive into
  `$OASIS_ROOT`, and `build_anatomy` produced targets for 544 training sessions.
- **Report framing**: a line in Limitations: derivative data products did not travel
  with the raw-scan package by default.

### 4.4 Pretraining-corpus overlap (ADR-0011)
- BrainIAC's pretraining corpus includes OASIS-3 and OASIS-2 (ADR-0011), and every
  training run prints a `UserWarning` about it. All three arms share the encoder, so
  arm-to-arm comparisons stay valid, but absolute ROC-AUC values must carry the ADR-0011
  caveat wherever they appear and must not be compared with published numbers.

---

## 5. Limitations (cumulative, for Section 5 / Conclusion)

- **Sample size**: 300 sampled subjects, about 60 in the test partition; 924 of 994
  sampled sessions preprocessed. Both ablations are underpowered (section 3).
- **Single source**: OASIS-3 only; no external validation cohort.
- **Tuning**: one seed, three settings per arm, two arms at a grid edge (4.1).
- **Weak learning signal**: several runs peaked within the first few epochs (4.2).
- **Pretraining overlap** (4.4) limits comparison of absolute numbers with the
  literature.
- **Compute**: single GPU; batch size 4 with gradient accumulation ×4.
- **Exclusions are not random (checked 2026-12-01).** All of them come from 1.5T
  scanners; they also lean younger and impaired (descriptive only). Generated by
  `python scripts/bias_check.py` → `docs/data/exclusion_bias_check.{csv,md}`. The
  1.5T counts, ages and label rates below are read from that output; the scanner model
  names come from the same metadata but are not in the generated table.
  - **Scanner (large confound).** 69 of 70 excluded sessions were acquired on a
    Siemens "Vision" scanner (1.5T), 1 on a "Sonata" (1.494T) — i.e. **100% of
    exclusions are on 1.5T scanners.** Of the 924 sessions that succeeded, only 18
    (1.9%) are on a 1.5T scanner (Sonata/Avanto); the other 906 (98.1%) are 3.0T
    (TrioTim, Biograph_mMR, MAGNETOM_Vida). The header-validity failure this project
    rejects on is tied to those scanners' files (untested why); the subjects it removes
    follow from who was scanned on them.
  - **Age.** Excluded sessions skew younger: mean age at visit 66.3 (median 67.8,
    n=69) vs. 70.2 (median 70.7, n=923) for the rest. Treated as descriptive only (a
    subject contributes several sessions, so a significance test would overstate
    certainty — none is reported). Whether this is separate from the scanner confound
    is not checked here.
  - **Label.** Of the 70, 58 fall in a partition with a known label (40 unimpaired,
    18 impaired): 31.0% impaired, versus **12.7% (107/843)** for the 924 that
    succeeded — the denominator excludes the 58 excluded-but-labeled sessions, so this
    is excluded vs. rest, not excluded vs. everything-including-itself. (An earlier
    draft of this doc used 901, the full cohort's labeled-session count *before*
    preprocessing, which double-counts the 58; corrected here.)
  - **Report framing**: this is not a minor caveat — rule 4a's exclusion is
    confounded with scanner almost completely, and leans toward younger and impaired
    sessions. The 924-session cohort actually used
    for training is systematically older and more 3T-scanner-heavy than the full
    994-session draw. State this plainly in Limitations, not just in this log.
- **Registration-target decision** (ADR-0012) rests on a comparison run with the old
  registration (1.1).

---

## To-do before report writing
- [x] Confirm the 70 vs 71 breakdown from `stage_results.jsonl` and update rule 4a (1.2)
  — done 2026-12-01.
- [x] Check whether the 70 exclusions correlate with age, label, or scanner
  (section 5) — done 2026-12-01, using the fuller OASIS-3 metadata
  (`OASIS3_MR_json.csv`, `OASIS3_UDSa1_participant_demo.csv`). Scanner is a near-total
  confound (100% of exclusions on 1.5T); the age and label leans are descriptive only.
- [x] Commit the bias-check analysis (numbers-only output) so its figures are
  generated, not typed, and confirm the label-lean denominator (section 5) — done
  2026-12-01: `scripts/bias_check.py` → `docs/data/exclusion_bias_check.{csv,md}`;
  denominator corrected to 12.7% (107/843).
- [x] Run `make compare` on the training machine and commit
  `experiments/final/paired_differences.{md,csv}` before the data is deleted (3.1) —
  done 2026-12-01. (Also fixed a Windows-only bug in `cli/compare.py`: `write_text`
  used the platform default encoding, which cannot encode the "→" in the generated
  markdown; now explicit UTF-8.)
- [x] Record in `docs/data/access-log.md` where `OASIS3_MR_json.csv` and
  `OASIS3_UDSa1_participant_demo.csv` came from (used for the bias check) — done
  2026-12-01.
- [ ] Pull 2–3 qualitative examples (registration before/after, a correctly and an
  incorrectly classified case) for Section 4/5 figures.
