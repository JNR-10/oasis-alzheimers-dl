# Experimental Protocol

The plan, the metrics, and what would falsify the hypothesis. Schedule, track ownership
and the scope gates live in [`implementation-plan.md`](implementation-plan.md).

Written before results exist. Amendments are appended with dates rather than edited in
place, so the distance between what was planned and what was run stays visible.

## The question

Does **longitudinal structural change** improve Alzheimer's detection over a controlled
single-scan model, and does **anatomy-guided auxiliary supervision** improve
representation quality — both measured without cognitive scores in the inference
pathway, and under subject-level partitioning?

The project does not claim longitudinal MRI modeling is new. LongFormer (WACV 2024)
precedes it. The claim is about what a *controlled* comparison shows.

## Arms

| Arm | Model | Role |
|---|---|---|
| B1 | 3D CNN / 3D ResNet, single scan | Transparent single-scan baseline |
| B2 | 3DSC-TF | Recent 3D convolution–Transformer comparison |
| B3 | LongFormer | Recent longitudinal comparison |
| **PA** | Shared visit encoder + temporal module | Treatment for ablation 1 |
| **PB** | PA + anatomy-guided auxiliary head | Treatment for ablation 2 |

## The two core ablations

Everything else is secondary. These two carry the project's claim.

**Ablation 1 — does longitudinal information help?** B1 versus PA. One variable changes:
the temporal module. Same encoder, same cohort, same partitions, same preprocessing,
same evaluation code. Restricted to subjects with two or more eligible visits, so the
architecture change is not confounded by a cohort change.

**Ablation 2 — does anatomy supervision help?** PA versus PB. One variable changes:
`λ · L_anatomy`. Note that PB's inference pathway is identical to PA's — the auxiliary
head is discarded — so any difference is attributable to the representation the
objective produced, not to extra information at test time.

## Metrics

Reported for every arm on the same held-out test subjects:

| Metric | Why it is here |
|---|---|
| ROC-AUC | Threshold-free ranking quality; the headline number |
| Balanced accuracy | Accuracy is uninformative under class imbalance |
| Macro-F1 | Weights the minority class equally |
| Sensitivity (impaired) | A missed impairment is the costly error |
| Specificity | Pairs with sensitivity; neither is readable alone |
| Confusion matrix | Shows where the errors actually fall |

Plain accuracy is not a headline metric. The predecessor's cohort was 76% negative, so
a model predicting one class reaches 76% while learning nothing.

## Uncertainty

A difference between arms is reported with its uncertainty or not at all. Repeated runs
across seeds where compute allows, bootstrap confidence intervals over test subjects
otherwise. A gap smaller than the spread across seeds is reported as "no detectable
difference," which is a real and publishable finding — the ablations are designed to be
informative when they come back negative.

## What would falsify the hypothesis

Stated in advance so the result cannot be reinterpreted after the fact:

- **Ablation 1 fails** if PA does not exceed B1 on ROC-AUC beyond run-to-run spread.
  Reported as: longitudinal information did not help *at this cohort size*, which is a
  claim about the experiment, not about longitudinal modeling in general.
- **Ablation 2 fails** if PB does not exceed PA by the same standard. Reported as: the
  auxiliary objective did not improve the representation at the tested `λ`.

## Guardrails

- The test partition is read **once per arm**, after that arm's training and tuning are
  complete. Every hyperparameter, including `λ` and the early-stopping point, is chosen
  on validation subjects.
- Partition assignment is drawn once and never redrawn.
- No arm gets preprocessing, augmentation, or a training budget another arm did not,
  except where the architecture makes it impossible — and that exception is reported.
- Negative and null results go in the report with the same prominence as positive ones.

## Scope under pressure

If access, compute, or cohort size fall short, cut in this order — baselines first,
core ablations last:

1. Drop B2 and B3 (the SOTA comparisons) and say so.
2. Drop the stretch goals entirely: pretraining transfer, calibration, interpretability,
   deployment demo, external validation.
3. Reduce input resolution and sequence length before reducing the number of arms.

The last thing to go is the controlled comparison, because a well-controlled negative
result is a finding and an uncontrolled positive one is not.

---

## Amendments

### 2026-11-22 — Subsampled cohort at reduced resolution

OASIS-3 access arrived. The full cohort is affordable to store but not to train on
repeatedly in the weeks remaining, so the protocol is amended under
[ADR-0010](../adr/0010-subsampled-cohort-and-reduced-resolution.md): **300 subjects
sampled at subject level, 2 mm isotropic, 96³ volumes, 3 visits per sequence.**

This exercises step 3 of *Scope under pressure* above — reduce resolution and sequence
length before reducing the number of arms — ahead of the pressure rather than under it.
Steps 1 and 2 remain available and unspent.

Two consequences change how results must be read, and neither is cosmetic:

**The study is powered for large effects only.** Roughly 60 test subjects means wide
subject-level bootstrap intervals. Every point estimate is reported with its interval,
and an ablation that comes back null is reported as *underpowered* rather than as
evidence that the component does not help. Concretely: a null is only informative here
if the interval excludes effects large enough to matter, and the report says which
effects it could not have detected.

**The sample is a draw, and draws are frozen.** Subjects are sampled once with a
recorded seed, before partitioning and before preprocessing, and never redrawn. Raising
the sample size later produces a different cohort; its numbers do not merge with these
and the difference between them is not an ablation. This is the same discipline as
ADR-0001 applied one step earlier, and it is easier to violate because the subjects that
vanish leave no trace in the partition.

Nothing else moves. The question, the five arms, the two core ablations, the three
controls, and the metric set are unchanged.

### 2026-11-29 — Tuning procedure, seed count, and B2/B3 cut

The presentation moved to 2026-12-03, which leaves about two days of training. Step 1 of
*Scope under pressure* is taken: **B2 and B3 are dropped.** Neither was built. Their
published numbers may be quoted only as context, labelled as coming from different data
and protocols and therefore not comparable.

How B1, PA and PB are tuned and run, fixed here before any of them is trained on the
real cohort (`configs/sweep.yaml`, `python -m oasis_dl.cli.sweep`):

- **Tuning.** Each arm trains three candidate settings on seed 42 and keeps the one with
  the highest validation ROC-AUC, the epoch its `best.pt` holds. A tie keeps the setting
  listed first. B1 and PA each try learning rates 3e-5, 1e-4 and 3e-4. PB starts from
  PA's chosen learning rate and tries λ = 0.03, 0.1 and 0.3, since ablation 2 changes
  only the auxiliary objective. Every arm gets three candidates, so no arm gets a larger
  tuning budget.
- **Seeds.** Each arm's chosen setting is trained on seeds 1, 2 and 3. Results are
  reported as the mean and spread across those three seeds.
- **Test.** Each final run is evaluated on test once, after all tuning and final runs
  are finished. Tuning candidates are never evaluated on test.

Three seeds is the least that shows any spread. A gap between arms smaller than that
spread is reported as "no detectable difference", as *Uncertainty* above says.

### 2026-12-12 — B2 reinstated after the test results; B3 only if time permits

The final report's rubric asks for a recent state-of-the-art baseline, so **B2 (3DSC-TF)
is reinstated**, reversing part of the 2026-11-29 cut. This is decided **after** B1, PA
and PB were evaluated on test. B2 is therefore a post-hoc addition: the report says so
wherever B2 appears and does not present it as planned before results existed.

What B2 can and cannot change:

- **The two core ablations stand as run.** B1, PA and PB are not retrained, retuned or
  re-evaluated, and the falsification rules above are unchanged. B2 adds a comparison;
  it does not reopen one.
- **B2 is compared with B1**, the other single-scan arm, on the same test subjects: the
  paired subject-level bootstrap and the across-seed spread, with the "no detectable
  difference" rule from *Uncertainty* above. B2 sees one scan, so it says nothing about
  ablation 1.

How B2 is built and run:

- **Reimplemented from the paper.** The upstream code has no licence, so none of it is
  copied. Every adaptation is listed in the report.
- **Adapted to this cohort's volumes.** 96³ at 2 mm, so patches are 16³ voxels instead
  of the paper's 32³ at about 1 mm, roughly the same physical size.
- **Patch selection is fitted on training subjects only.** 3DSC-TF picks its patches
  with a per-patch test between impaired and cognitively normal scans. That uses labels,
  so it is fitted once on the training partition and recorded with the run. Validation
  and test subjects never inform it (ADR-0001).
- **Same procedure as the other arms** (2026-11-29 amendment): B1's cohort, partitions,
  preprocessing and target visits; three candidate settings on seed 42, fixed in
  `configs/sweep.yaml` before B2 trains on the real cohort and chosen by validation
  ROC-AUC; the chosen setting on seeds 1, 2 and 3; each final run evaluated on test
  once, after B2's tuning and final runs are done. B2 has no pretrained weights, unlike
  the BrainIAC encoder the other arms share; that difference comes with the architecture
  and is reported.
- **No cognitive scores**, as for every arm (ADR-0002).

**B3 (LongFormer) stays cut** unless B2 is finished with time to spare before the report
deadline. If B3 is attempted, a further dated amendment first records how it is adapted,
including how its flow fields are made and that it runs at 96³ rather than as
published, and the same post-hoc rules apply. Until then the report describes B3 as not
built.

Published 3DSC-TF and LongFormer numbers remain context only: different data and
protocols, not comparable.

### 2026-12-13 — B2 compared with B1 by seed spread; paired bootstrap on two seeds

The 2026-12-12 amendment planned to compare B2 with B1 using "the paired subject-level
bootstrap and the across-seed spread". That paired bootstrap needs every B1 run's
per-visit test predictions. When the project moved to a new training machine, the
backup of the old one turned out to be truncated. The only predictions that survive are
B1's seeds 1 and 2. B1 seed 3's predictions and every PA and PB prediction are gone.
Making them again would mean evaluating those runs on test a second time, which the
guardrails forbid (the test partition is read once per arm). This amendment is recorded
**before B2's test partition is read**, and the comparison it fixes does not depend on
any B2 result.

**The B2 comparison becomes:**

- **Main: the across-seed spread.** B1 against B2, three seeds each, with the "no
  detectable difference" rule from *Uncertainty* above. It needs only each run's
  committed `results.json`, which all of B1's runs still have.
- **Supplement: the paired subject-level bootstrap from B1 to B2, on seeds 1 and 2
  only.** It is labelled a supplement wherever it appears, written to its own file
  (`experiments/final/paired_differences_b1_b2.{md,csv}`, made with
  `compare --pairs B1:B2 --seeds 1 2`), and reported whatever it shows. Seed 3 is left
  out because B1's seed-3 predictions are lost. That is not a choice made after seeing
  any result. The comparison never drops a seed on its own: `--seeds` names the seeds,
  and a requested seed with no predictions is an error.

**What stands as committed:** the paired differences already committed for B1 → PA and
PA → PB (`experiments/final/paired_differences.{md,csv}`). They were computed before the
predictions were lost and are not recomputed.

**Figures:**

- `roc_curves.png` stays as committed, showing B1, PA and PB. It needs every run's
  predictions, so it is not redrawn. `make figures` skips it with a log line and leaves
  the committed file untouched. B2 does not appear in it.
- The ROC-AUC bar chart (`roc_auc_by_arm.png`) and the validation curves
  (`validation_curves.png`) are drawn from `results.json` and the training histories, so
  they are redrawn with B2 added.
- A PDF is now saved beside each redrawn PNG, for documents that need vector figures.
  `roc_curves.png` stays raster only.
