# Presentation Prep Notes

Not committed/pushed (lives in `donotcheckin/`, which is gitignored). Source material
only — compiled from the repo's own docs (proposal, survey, ADRs, protocol, cohort
definition, access log, failure-analysis log, generated results tables) so slides can be
built from real text instead of memory. Every number below has its source named. Where
the repo does not have an answer, it says so explicitly rather than guessing — **do not
fill these in without a real source**:

> **Not available anywhere in the repo — do not guess:**
> - Inference latency, memory footprint at inference, or any deployment/edge numbers.
> - A full cohort-wide age/sex/scanner/education breakdown by partition and label
>   (`docs/data/cohort-definition.md` "Cohort balance" section is explicitly `_tbd_`).
> - Qualitative before/after registration images or correctly/incorrectly classified
>   case examples (listed as a to-do in `docs/failure-analysis.md`, not yet pulled).
> - Why the exclusions are confounded with the 1.5T scanner specifically (the doc calls
>   this "untested why" — a fact is confirmed, its cause is not).
> - Training wall-clock/GPU-hours as a formal cost figure (approximate per-run timings
>   exist in chat history but were never recorded as a committed number).

Your own two files already on GitHub (`docs/failure-analysis.md`,
`docs/project-journal.md`) are the primary source for sections 4 and 5 below; this doc
pulls in the rest (1–3) and cross-references rather than duplicating at length.

---

## 1. Application & Problem Context

**The application.** Early, accurate Alzheimer's disease detection from structural
(T1-weighted) MRI. Clinically important because early detection matters for
intervention and monitoring disease progression. (`docs/proposal/project_proposal.tex`,
Background and Motivation.)

**Why it's hard** (from the proposal and the novelty/feasibility audit,
`docs/audits/ai_novelty_feasibility_audit.md`):
- Subtle anatomical changes are confounded by age, scanning variation, and clinically
  correlated covariates.
- Plain "MRI → Alzheimer's classifier" is a *saturated* research area — the audit calls
  it explicitly a "red-ocean" problem. Many CNN/Transformer/hybrid systems already
  report this task, and reported accuracy is often inflated by visit-level splits,
  leakage between a subject's own visits, small cohorts, or clinical variables that are
  near-duplicates of the label.
- **Direct motivating finding from the team's own predecessor project** (CMPE-257,
  OASIS-1, tabular + 104 MRI-derived features): a model using **MMSE alone** (one
  feature) reached **86.9% accuracy**, matching the full 8-feature baseline. MMSE
  carried 37.8–61.7% of feature importance across tree models. That is a textbook
  circularity problem — the model was predicting dementia from a test that already
  measures dementia, not from imaging signal. This is the direct reason MMSE/cognitive
  scores are banned from inference in this project.

**The exact problem this project addresses** (proposal §Problem Formulation):
predict, from one or more longitudinal T1-weighted MRI scans of a subject (plus the
elapsed time between visits), whether that subject is cognitively normal or shows
Alzheimer's-related impairment at a target visit — **without using cognitive-test
scores as an inference feature.**

**Constraints named up front** (proposal + ADRs, all real and load-bearing, not
hypothetical "latency/edge" constraints — this is a research project, not a deployment
one):
- OASIS-3 access/approval timing (resolved: granted 2026-11-09).
- Irregular visit schedules, missing labels, class imbalance.
- Preprocessing failures silently changing the cohort if not caught (this happened —
  see §5 / `docs/failure-analysis.md` §1).
- 3D GPU memory — a ViT-B/16 over 96³ volumes needs a GPU; CPU is "not plausible" for
  the real arms (ADR-0011).
- Semester length — five weeks total, which is why scope was cut twice (see §2).

**Success criteria** (proposal, confirmed unchanged in `docs/protocol/README.md`):
ROC-AUC (headline, threshold-free), balanced accuracy, macro-F1, sensitivity for the
impaired class, specificity, confusion matrices. Explicitly **no arbitrary accuracy
target** and plain accuracy is explicitly *not* a headline metric (the predecessor's
cohort was ~76% negative, so predicting one class alone reaches 76%).

---

## 2. Existing Technical Landscape & Baselines

Source: `docs/survey/literature_sota_survey.md` (verified against papers/repos
2026-09-06) and `docs/protocol/README.md`.

**What the survey found** (7 papers reviewed):

| Work | What it does | Why it's relevant | Gap vs. this project |
|---|---|---|---|
| **LongFormer** (WACV 2024) | 3D CNN + Transformer, pairs a current scan with a deformation/optical-flow field from a prior scan. Evaluated on ADNI/OASIS-2/AIBL, not OASIS-3. | Closest published precedent for longitudinal 3D MRI AD classification. | Pairwise design doesn't generalize to >2 visits naturally; needs registration quality not guaranteed project-wide; its own repo would become the only comparison arm if reused directly. |
| **3DSC-TF** (2025, *Expert Systems with Applications*) | 3D depthwise-separable CNN + Transformer fusion. | Recent AD-specific 3D CNN-Transformer candidate. | Small/old public implementation (Python 3.5.2, PyTorch 1.10.1), not built around longitudinal subject sequences. |
| Joint Transformer (2024, *Sci Reports*) | ViT features across anatomical planes, treated as a "time series" of slices (not repeated visits). | Shows very high reported accuracy often tracks preprocessing/split choices, not necessarily the architecture. | Random splits, not subject-level; not reusable as a controlled baseline here. |
| VoCo (CVPR 2024) | Self-supervised 3D volume-contrastive pretraining. | Candidate pretraining source when labeled data is scarce. | Not an AD classifier; pretrained on CT, not OASIS T1 MRI. |
| OpenMind (2024 preprint) | 3D SSL benchmark/framework, ~114k brain MRI pretraining corpus. | Domain closer to OASIS than CT-only resources. | Framework/pretraining resource, not a ready classifier. |
| SuPreM (ICLR 2024) | Supervised 3D pretrained backbones, mostly CT/abdominal. | Contrast point for supervised vs. self-supervised pretraining. | CT→T1 MRI transfer is an open question, kept as stretch-only. |
| Med3DInsight (2025 preprint) | 3D encoder aligned to a 2D multimodal LLM. | Recent 3D representation-learning direction. | Not AD/longitudinal-specific; heavy extra engineering burden; explicitly out of minimum scope. |

**What this project actually ran as a baseline, and why the others were dropped**:
the original plan (proposal + `docs/protocol/README.md`) specified **5 arms**: B1 (3D
ResNet single-scan baseline), **B2 (3DSC-TF)**, **B3 (LongFormer)**, PA (proposed,
longitudinal), PB (proposed, +anatomy supervision). Per the **2026-11-29 protocol
amendment**: *"The presentation moved to 2026-12-03, which leaves about two days of
training. Step 1 of Scope under pressure is taken: B2 and B3 are dropped. Neither was
built."* Their published numbers "may be quoted only as context, labelled as coming
from different data and protocols and therefore not comparable." **This is a real,
citable scope cut, not an oversight — say so plainly in the talk.**

**What novelty is actually being claimed** (the audit is explicit and should probably
be paraphrased directly on a slide): *"The project must not claim to be the first to
use longitudinal MRI for Alzheimer's classification."* Not novel: 3D CNN/ResNet AD
classification, CNN+Transformer hybrids, longitudinal MRI for AD (LongFormer is an
explicit precedent), using hippocampal/ventricular measures as signal. What's claimed
instead: **a controlled comparison** — same cohort, same preprocessing, same evaluation
code, one variable changed at a time — of (a) whether longitudinal information helps
over a single scan, and (b) whether anatomy-guided auxiliary supervision helps, while
keeping cognitive scores out of inference and subjects strictly inside one partition.

---

## 3. What We Did (System Design & Methodology)

### 3.1 The five arms became three

| Arm | Model | Role | Status |
|---|---|---|---|
| B1 | 3D ResNet18 (33.2M params) / shared ViT-B encoder, single scan | Transparent baseline | **Built & run** |
| ~~B2~~ | 3DSC-TF | SOTA comparison | **Dropped** 2026-11-29 (compute/schedule) |
| ~~B3~~ | LongFormer | SOTA comparison | **Dropped** 2026-11-29 (compute/schedule) |
| PA | Shared visit encoder + temporal attention | Ablation 1 treatment | **Built & run** |
| PB | PA + anatomy-guided auxiliary head | Ablation 2 treatment | **Built & run** |

### 3.2 The two core ablations (the actual claim of the project)

From `docs/protocol/README.md`, stated *before* any real-data result existed:

- **Ablation 1**: B1 vs. PA. One variable changes — the temporal module. Does seeing a
  subject's visit history (vs. just the target visit) help?
- **Ablation 2**: PA vs. PB. One variable changes — `λ · L_anatomy` added to the loss.
  PB's inference pathway is *identical* to PA's (the auxiliary head is discarded at
  inference), so any difference is attributable to what the auxiliary objective did to
  the learned representation, not to extra information at test time.

Both were **pre-registered as falsifiable**: "Ablation 1 fails if PA does not exceed B1
on ROC-AUC beyond run-to-run spread" / "Ablation 2 fails if PB does not exceed PA by the
same standard." (Results: §4 below.)

### 3.3 Data pipeline

**Dataset**: OASIS-3 (LaMontagne et al., 2019) — longitudinal neuroimaging + clinical +
cognitive data. Access granted 2026-11-09.

**Cohort construction** (`docs/data/cohort-definition.md`, `ADR-0010`, `ADR-0004`):
1. Label rule (ADR-0004, accepted 2026-11-24): a target visit is **impaired** if the
   nearest clinical assessment within **180 days** gives CDR > 0, **cognitively
   normal** if CDR = 0. A visit with no assessment inside that window is never labeled
   — kept only as unlabeled history ("context visit"), never relabeled as normal. 180
   days was chosen from the real gap distribution: 90 days would leave only 291
   multi-visit subjects (below the needed sample); 180 days clears it with headroom
   (600 multi-visit subjects).
2. Subject sample (ADR-0010, 2026-11-22): compute could not afford the full eligible
   pool, so **300 subjects** were sampled once, at subject level, with a recorded seed
   (`20261122`), from the 600-subject pool of subjects with ≥2 labeled visits. Resized
   to **96³ volumes**. Up to **3 visits per sequence**, counting back from the target
   visit. (A first draft sample was discarded entirely on 2026-11-27 — before any
   preprocessing or training — because it was drawn from the wrong pool and left 144 of
   300 subjects with only one eligible visit; it was redrawn correctly.)
3. Partitions: 60/20/20 train/val/test, **by subject**, seed 42, drawn once, never
   redrawn (ADR-0001). Resulting split: 180 train / 60 val / 60 test subjects (515 /
   182 / 204 target visits, pre-preprocessing).
4. Visit-count distribution in the 300-subject sample (pre-preprocessing): 134 subjects
   with exactly 2 visits, 72 with 3, 94 with 4+. No subject has fewer than 2 (the
   sampling pool required it).

**Preprocessing pipeline** (`docs/protocol/preprocessing.md`, one pipeline applied
identically to every arm so no arm gets an uncontrolled advantage): orientation
standardization → N4 bias correction → rigid registration to a reference → HD-BET brain
extraction → resize to 96³ → intensity normalization (z-score). Stage order is
load-bearing (bias correction before extraction; extraction before registration).

**Registration target** (ADR-0012, accepted 2026-11-27): each subject's first
successfully-preprocessed visit becomes that subject's own reference; every later visit
is rigidly registered to *that* reference first, then the whole subject is carried onto
the BrainIAC template through one composite transform. Chosen over registering every
visit independently to the template, because independent registration risks absorbing
the within-subject atrophy signal the temporal module exists to read. Measured on 10
train-partition subjects / 73 paired visits: pooled mean voxel difference 0.88
(within-subject-first) vs. 0.97 (template-only) — lower is better, so the pre-registered
preference was kept. **Caveat stated directly in the ADR**: this comparison ran before
the registration bug (next section) was found and fixed, on the old registration code;
the decision stands on the pre-registered reasoning, not on that table being re-measured
with the fix.

**A real preprocessing bug, caught by visual QC, root-caused, and fixed** — this is
probably the single best "negative result / failure diagnosis" story for section 5, see
`docs/failure-analysis.md` §1.1 for full detail. One-line version: the rigid
registration's optimizer started from the image box's geometric center instead of the
head's intensity center, and mixed radians and millimeters as if they were the same
unit — so an off-center head could come out visibly rotated while every pipeline stage
still reported success. Found by eyeballing output, not by any automated check; an
automated outline-consensus QC score under-caught it because enough outputs were bad
that the "consensus" shifted too. Fixed with a better initializer
(`CenteredTransformInitializerFilter.MOMENTS`) and proper per-parameter optimizer
scaling (`SetOptimizerScalesFromPhysicalShift()`).

**Header-validity exclusions**: 70 of 994 attempted sessions (7%) were rejected before
registration even ran, because their raw NIfTI header made no orientation claim at all
(`qform_code`/`sform_code` both 0) or had a pathologically coarse voxel size — no
registration algorithm can fix a file that states no orientation. Final yield: **924 /
994 sessions preprocessed successfully.**

### 3.4 Model architecture

**Shared visit encoder** (ADR-0005, ADR-0011): the *same* 3D network encodes every
visit of every arm — this is what makes B1 vs. PA a clean one-variable comparison (the
single-scan model is literally this architecture with the temporal module removed).
Chosen over LongFormer's pairwise deformation-field design because that design needs a
natural single representation for >2 visits and depends on registration quality that
can fail silently project-wide.

Encoder choice: **ViT-B/16, 88.3M parameters, initialized from BrainIAC's
self-supervised weights** (pretrained via SimCLR on ~32k brain MRIs), not a randomly
initialized ResNet18 (33.2M params, also built and kept as the from-scratch reference).
Rationale (ADR-0011): a randomly-initialized encoder fit on ~450 training sequences
has a capacity-to-data ratio nothing fixes; self-supervised pretraining on tens of
thousands of brain MRIs is the actual answer, not shrinking the model. **Real,
disclosed limitation**: BrainIAC's pretraining corpus *includes* OASIS-3 and OASIS-2,
so the encoder has seen scans belonging to subjects who land in this project's test
partition. This is not a label leak (fully self-supervised, no CDR/MMSE in pretraining)
and it's constant across all three arms (so it cancels in the ablation contrasts this
project actually claims) — but it does inflate absolute numbers, which the project
states are **not comparable to from-scratch literature**. Every training run prints a
`UserWarning` naming this.

**Temporal module** (ADR-0005, ADR-0006): a temporal-attention module combines a
subject's visit embeddings, explicitly conditioned on the **real elapsed time** between
visits (continuous input, not a position index). Chosen over standard positional
encoding specifically because two subjects with identical embedding sequences but very
different real-world spacing should *not* be read identically — atrophy *rate* is the
clinical signal of interest. Age at visit is deliberately **not** given to the model as
an input, on the same shortcut-avoidance reasoning (it correlates strongly with the
label through normal aging).

**Anatomy-guided auxiliary head** (ADR-0007, ADR-0009, PB only): predicts structural
quantities (hippocampal volume, ventricular volume, entorhinal cortex volume, etc.)
during training only; discarded at inference. Combined objective:
`L_total = L_classification + λ · L_anatomy`. Targets come from OASIS-3's own shipped
FreeSurfer outputs (`aseg.stats`/`aparc.stats`), **not** re-segmented by this project —
chosen specifically because a target source produced by this project's own model could
re-introduce the exact circularity problem the project exists to avoid. Not every
session has FreeSurfer output (only QC-passed sessions ship it); a training session
without a target is simply excluded from the auxiliary loss, costing nothing since
targets are only needed for training subjects.

**Training**: batch size 4 with gradient accumulation ×4; max 60 epochs with early
stopping (patience 15, on validation ROC-AUC); mixed precision / conservative 3D
augmentation (small rotations/translations/scaling/intensity, same augmentation applied
across a subject's own visits so augmentation doesn't fake apparent change between
visits).

**Tuning and final protocol** (protocol amendment 2026-11-29, fixed *before* any arm
touched real data): each arm tunes 3 candidate settings on one seed (42), keeps the
validation-ROC-AUC winner; B1/PA tune learning rate ∈ {3e-5, 1e-4, 3e-4}, PB inherits
PA's winning learning rate and tunes λ ∈ {0.03, 0.1, 0.3}. Each arm's winning setting is
then trained on **3 seeds** (1, 2, 3). The test partition is read exactly **once per
arm**, only after all tuning and all final runs are complete.

**Reproducibility contract** (ADR-0008): `src`-layout installed package; every arm
differs from another by a named Hydra config override, not a near-duplicate file (if a
comparison needs more than one override line, that's a sign the configs are hiding an
uncontrolled difference); every run records its own config, git commit, seed, and
library versions beside its metrics. Imaging data, derivatives, and model weights never
enter git (OASIS Data Use Agreement, enforced by `.gitignore` + CI).

---

## 4. Experiments & Ablation Studies (Core Focus)

All numbers below are from committed, generated files — `results/tables/results.md`,
`experiments/final/paired_differences.md`, `docs/data/exclusion_bias_check.md` — never
typed by hand, per this project's own rule ("a hand-copied number is a number that can
silently stop matching the run that produced it").

### 4.1 Final test-set result (seed-averaged across seeds 1/2/3, per-visit)

| Arm | Test ROC-AUC | Across-seed range |
|---|---|---|
| B1 (baseline) | 0.689 | [0.657, 0.722] |
| PA (longitudinal) | 0.725 | [0.699, 0.754] |
| PB (anatomy-aux) | 0.710 | [0.691, 0.743] |

(Per-subject aggregation and the other metrics — balanced accuracy, macro-F1,
sensitivity, specificity, confusion-matrix counts — are all in
`results/tables/results.md`; pull the exact rows needed for a slide from there rather
than retyping, since that file is the generated source of truth.)

**Important reading note directly from the log**: with 3 seeds, the range above is
*not* a confidence interval — it's just the lowest/highest of 3 seeds. The actual 95%
bootstrap interval (over test subjects, 1000 resamples) for each *individual* run is
much wider and lives in that run's own `results.json`.

### 4.2 Ablation 1 — does longitudinal information help? (B1 vs. PA)

**Result: fails the pre-registered test — no detectable difference.** PA's mean is
above B1's, but the gap is smaller than the spread across the 3 seeds. Per the
2026-11-22 protocol amendment, this is reported as **underpowered** (only ~60 test
subjects), *not* as evidence longitudinal information doesn't help.

**Paired, subject-cluster bootstrap** (`experiments/final/paired_differences.md` —
pairs same-seed B1/PA runs directly on the shared 192 test visits, 1000 resamples,
seed 0):

| Seed | ROC-AUC diff (PA − B1) | 95% interval | Detectable (80% power) |
|---|---|---|---|
| 1 | +0.096 | [+0.035, +0.172] | 0.098 |
| 2 | +0.000 | [-0.102, +0.095] | 0.141 |
| 3 | +0.011 | [-0.079, +0.114] | 0.138 |

Every interval but seed 1's contains 0. The log is explicit that this should **not**
be read as "seed 1 shows the effect" — with six total intervals across both ablations
at 95%, one excluding 0 by chance is unsurprising; the pre-registered rule judges the
gap against spread across seeds, not any single seed.

### 4.3 Ablation 2 — does anatomy supervision help? (PA vs. PB)

**Result: fails the pre-registered test.** PB's mean is *not* above PA's — same
underpowered caveat applies.

| Seed | ROC-AUC diff (PB − PA) | 95% interval | Detectable (80% power) |
|---|---|---|---|
| 1 | -0.058 | [-0.133, +0.017] | 0.107 |
| 2 | +0.021 | [-0.015, +0.059] | 0.053 |
| 3 | -0.008 | [-0.071, +0.056] | 0.091 |

### 4.4 Tuning-stage notes relevant to how to read the ablations

- Tuning used **one seed only**. B1 picked the *highest* learning rate tried (3e-4) and
  PB picked the *highest* λ tried (0.3) — both at the edge of their grid, meaning a
  better setting might lie beyond what was tried. PA's winning learning rate (1e-4) was
  the *middle* value tried. This could mechanically favor PA in ablation 1 and
  disfavor PB in ablation 2 — worth saying on the slide rather than letting the null
  results stand unexplained.
- Several runs (2 of PB's 3 tuning candidates, one PA final seed) hit their best
  validation ROC-AUC at **epoch 0** — i.e., essentially no additional learning beyond
  what the pretrained encoder already provided. `make figures` → `validation_curves.png`
  shows this directly.

### 4.5 Ablation studies as a joint narrative

Both core ablations came back negative, by the *same* pre-registered standard, at the
*same* sample size. The protocol explicitly designed for this outcome in advance
("the ablations are designed to be informative when they come back negative") — this
is the correct framing for the talk, not an apology.

---

## 5. Key Insights & Negative Results

This section should lean almost entirely on your committed `docs/failure-analysis.md`
— it already has the full, dated, source-cited log. Summarized pointers to what's in
it, so the talk doesn't have to re-derive it live:

1. **Registration bug (§1.1)** — the best single "diagnosed and fixed a real failure"
   story. Stage reported success; output was visibly wrong; automated QC under-caught
   it; root cause was a specific, nameable optimizer bug; fixed, re-validated on the
   actual previously-broken subject.
2. **Header-validity exclusions, 7% of the cohort (§1.2, §3.4 above)** — a data
   limitation, not a method failure; exact reason breakdown (69 "no orientation", 1
   "voxel size too coarse") is committed, numbers-only, in
   `docs/data/exclusion_bias_check.md`.
3. **The exclusions are not random — a real, disclosed bias (§5 of the failure-analysis
   doc)**: **100% of the 70 excluded sessions were on a 1.5T scanner model**, versus
   only 1.9% of the 924 that succeeded; excluded sessions also skew younger (mean 66.3
   vs. 70.2) and more often impaired (31.0% vs. 12.7%, correct denominator). This is
   arguably the single most important "negative result" slide in the whole deck: the
   final 924-session training cohort is **not** a random subsample of the 994 sessions
   drawn — it's systematically shifted toward newer scanners and older subjects.
4. **Both pre-registered ablations failed** (§4 above) — a well-controlled negative
   result, explicitly anticipated and designed for by the protocol, not a surprise or a
   failure of execution.
5. **PB's auxiliary λ picked the edge of its tuning grid, and several runs plateaued at
   epoch 0 (§4.1/§4.2 of the failure-analysis doc)** — a plausible partial explanation
   for why ablation 2 in particular came back null, worth stating as a hypothesis, not
   a conclusion (it wasn't re-tested with a wider grid, deliberately, per protocol: "a
   grid widened after seeing results is a second search").
6. **BrainIAC pretraining-corpus overlap (ADR-0011)** — a disclosed, structural
   limitation on how absolute numbers can be compared to published literature; doesn't
   affect the arm-to-arm ablation contrasts since it's constant across all three arms.
7. **A missing derivative file blocked PB entirely for a while** — the FreeSurfer
   spreadsheet needed for anatomy targets wasn't on the training machine; found, wired
   in, documented in the access log. A real engineering/data-logistics failure mode,
   distinct from anything about the model.
8. **Scope was cut once, early and deliberately**: B2 (3DSC-TF) and B3 (LongFormer)
   were dropped on 2026-11-29 for schedule reasons, following the protocol's
   pre-committed cut order (baselines first, core ablations last). Worth stating
   plainly rather than leaving the five-arm table from the proposal unexplained.

---

## Open items if there's time to close them before the deck is built

- Qualitative figures (registration before/after; a correctly vs. incorrectly
  classified test case) — not pulled yet.
- Whether the scanner confound is *why* those scans failed the header check (plausible,
  stated as "untested" in the log — do not assert it as proven on a slide).
- Full cohort-wide covariate balance table (age/sex/scanner/education by partition and
  label) is still `_tbd_` in `docs/data/cohort-definition.md`.
