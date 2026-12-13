# Longitudinal MRI Modeling for Cognitive Impairment: Final Report Draft

**Draft for team review.** The cohort accounting, run records, and generated comparison
linked below are the sources of record. Demographic balance by partition and the
final human review still need to be completed before submission.

## Abstract

We compared four models on structural MRI from OASIS-3 using subject-level partitions
and shared preprocessing. B1, PA and PB used a shared pretrained encoder; B2 was a
single-scan 3DSC-TF reimplementation trained from scratch. Across three seeds, visit-level
ROC-AUC was 0.689 for B1, 0.725 for PA, 0.710 for PB and 0.575 for B2. The two planned
longitudinal and anatomy-supervision ablations did not meet the pre-registered criterion
for detectable improvement beyond run-to-run spread. B2 was added after the original
arms' test results were known; a supplementary B1-to-B2 paired bootstrap on the two
recoverable seeds included zero for both comparisons. Follow-up training-only diagnostics
found B2 stalled under mixed precision, so its score evaluates this adaptation rather
than isolating the architecture. These small, variable results do not establish that
either component is ineffective or that B2 is worse. Interpretation is limited by the
small cohort, nonrandom preprocessing exclusions, pretraining overlap, and absence of
external validation. The test partition contained 60 subjects and 192 target visits;
bootstrap intervals resampled subjects so a person's visits remained together.

## 1. Introduction

Structural MRI offers a way to study anatomical changes associated with cognitive
impairment. Repeated visits may contain information that a single scan cannot capture,
but a fair comparison must avoid placing visits from the same person in both training
and test partitions. This project asks whether longitudinal inputs improve on a
single-scan control and whether an auxiliary anatomy objective improves the
longitudinal model.

Longitudinal MRI modeling is not novel: LongFormer is an existing example. Our
contribution is the controlled comparison under a shared cohort and evaluation
protocol, not a claim to have invented longitudinal modeling. Differences in datasets,
labels, preprocessing and splits also prevent a direct ranking against published
results. See the [literature survey](survey/literature_sota_survey.md) and
[experimental protocol](protocol/README.md).

## 2. Data and cohort

The study used the OASIS-3 T1-weighted MRI cohort. A target visit was labeled
impaired when its nearest Clinical Dementia Rating (CDR) assessment within 180 days
had `CDRTOT > 0`, and cognitively normal when it had `CDRTOT = 0`. A visit without
an assessment in the window could serve as context but not as a labeled target.
CDR is itself based on cognitive assessment, so excluding cognitive scores from
model inputs does not make the label independent of cognitive assessment.
The [label decision](adr/0004-label-definition-and-target-visit.md) records the rule.

To fit the compute budget, 300 subjects were sampled from the 600 with at least two
labeled visits, with sample seed 20261122. Partitions were drawn by subject with seed
42. The [cohort definition](data/cohort-definition.md) contains the inclusion
accounting, pre-preprocessing partition and label balance tables, and visit-count
distribution. These are subject-level sample counts, not a description of the entire
OASIS-3 population.

The final preprocessing run succeeded for 924 of the 994 sampled sessions and
excluded 70 at orientation; none were skipped for a missing raw scan. The failed
sessions include both labeled and context visits, so these counts are not all model
targets. Seven sampled subjects lost all eligible target visits. The held-out
evaluation used 60 subjects and 192 target visits. See the
[cohort definition](data/cohort-definition.md) and
[recorded final runs](../experiments/final/).

**Still needed:** age, sex, scanner and education balance by partition and label
remain `_tbd_` in the cohort definition. The separate
[exclusion-bias table](data/exclusion_bias_check.md) compares excluded and retained
sessions, but is not a substitute for that partition-level balance table.

## 3. Methods

### Preprocessing and quality control

The pipeline standardizes orientation, applies N4 bias correction, registers the
full-head scan to the BrainIAC template using the subject reference, performs HD-BET
brain extraction, resizes to a 96-cubed grid and normalizes intensity. The effective
spacing is anisotropic, not 2 mm isotropic. The
[preprocessing specification](protocol/preprocessing.md) records the order and
spacing.

Visual quality control found a registration problem despite successful stage status.
The registration initialization and optimizer scaling were corrected before the final
preprocessing run. Automated outline comparison was used for triage but could miss
misalignment when many outputs were affected. The earlier registration-target
comparison used the old registration code and was not repeated after the fix; it is
not evidence of comparative performance under the corrected pipeline. See the
[failure analysis](failure-analysis.md) and [ADR-0012](adr/0012-registration-target.md).

### Model arms and training

B1, PA and PB used a BrainIAC-pretrained 3D ViT-B/16 encoder. B1 read the target visit
alone. PA used the shared encoder across visits followed by temporal attention with
elapsed time. PB added an anatomy-prediction auxiliary objective during training; its
classification inference path did not require anatomy targets. The two planned
ablations are B1 versus PA and PA versus PB. These arms were restricted to the same
longitudinal-eligible cohort to avoid confounding an ablation with a change in cohort.

B2 is a single-scan reimplementation of 3DSC-TF, trained from scratch without
pretrained weights. The upstream implementation had no licence, so the model was
reimplemented from the paper rather than copied. B2 was added after B1, PA and PB had
been evaluated on test and is compared only with B1, not with the longitudinal arms.
For 96-cubed inputs, it uses 16-cubed patches at stride 8, retains 60 patches, and has
embedding dimension 96 with four transformer layers and eight heads. Patch selection
was fitted on training subjects only. B2 used the shared training loop, rather than
the upstream optimizer and scheduler, and no arm used training augmentation. These
adaptations and the dated decision are recorded in the
[protocol](protocol/README.md). See also the
[encoder decision](adr/0011-pretrained-vit-encoder.md).

Each arm received three candidate settings on one tuning seed; validation ROC-AUC
selected the setting. Each selected setting was then trained with three final seeds.
Thresholds were selected on validation and applied to test. The held-out test
partition was evaluated once per final run after tuning and training. The
[sweep configuration](../configs/sweep.yaml),
[tuning selection](../experiments/tuning/selection.json), and
[run records](../experiments/final/) preserve the settings and provenance.

### Evaluation and uncertainty

ROC-AUC was the primary threshold-free metric; balanced accuracy, macro-F1,
sensitivity and specificity were also recorded. Results are available per target
visit and per subject. Bootstrap resampling is over subjects, preserving their visits
together. Across-seed minimum and maximum describe training variability and are **not**
confidence intervals. Per-run subject-bootstrap intervals describe sampling
uncertainty for an individual model. The generated
[paired differences table](../experiments/final/paired_differences.md) preserves the
original B1-to-PA and PA-to-PB comparisons using subject-cluster bootstrap intervals;
its detectable-effect estimates account for test-sampling variance but not
between-seed variation. B2's main comparison uses across-seed spread. Because only B1
seeds 1 and 2 test predictions were recovered, its supplementary
[paired bootstrap](../experiments/final/paired_differences_b1_b2.md) covers those
seeds only. Missing predictions were not recreated or re-evaluated. This analysis was
fixed by the 2026-12-13 protocol amendment before B2's test results were read. See the
[evaluation specification](protocol/evaluation.md) and
[failure analysis](failure-analysis.md).

The subject split avoids the direct leakage that can arise when visits of one person
appear in both training and test. Scores may consequently differ from studies using
visit-level splits, but a difference in scores alone does not establish that the split
is its cause.

## 4. Results

The three-seed mean visit-level ROC-AUC and across-seed ranges are:

| Arm | Role | Mean ROC-AUC [min, max across seeds] |
|---|---|---:|
| B1 | Pretrained single-scan control | 0.689 [0.657, 0.722] |
| PA | Longitudinal attention | 0.725 [0.699, 0.754] |
| PB | PA with anatomy auxiliary objective | 0.710 [0.691, 0.743] |
| B2 | Single-scan 3DSC-TF, trained from scratch | 0.575 [0.440, 0.673] |

Ranges are training-seed minima and maxima, **not confidence intervals**; the generated
[results table](../results/tables/results.md) contains the recorded values. B2's
per-seed ROC-AUCs were 0.614, 0.673 and 0.440, a wider spread than B1. The main B2
comparison is descriptive across the three seeds: B2's mean is lower than B1's, with
substantial seed variability.

Training-only diagnostics help interpret this result ([collaborator's diagnostic
summary](https://github.com/JNR-10/oasis-alzheimers-dl/pull/58#issuecomment-7667782243)).
In a 150-epoch mixed-precision run on the full training partition, loss changed from
1.224 to 1.221, median weight change was 0.09%, and ROC-AUC was 0.38 on a fixed
64-scan training slice. With the same settings in fp32 for 40 epochs, loss changed
from 1.198 to 0.121, median weight change was 4.7%, and training-slice ROC-AUC
reached 1.000. These are diagnostics on training data only, not validation or test
results; the fp32 fit does not establish generalization. The evidence indicates that
the shared mixed-precision setting stalled this B2 implementation. It does not show
that 3DSC-TF itself is ineffective.

The two planned core ablations remain **underpowered, with no detectable improvement
under the pre-registered across-seed criterion**. PA's mean ROC-AUC exceeded B1's, but
not beyond run-to-run spread. PB's mean ROC-AUC did not exceed PA's by that criterion.
These results do not prove that either component lacks benefit.

The [generated paired table](../experiments/final/paired_differences.md) reports
per-seed differences, 95% subject-bootstrap intervals and detectable-effect
estimates. Its mean paired ROC-AUC differences across seeds are +0.036 for B1 to PA
and -0.015 for PA to PB; the linked per-seed intervals describe test-sampling
uncertainty, not uncertainty on those means. One B1-to-PA seed has an interval above
zero; the other two include zero.
This individual interval does not supersede the across-seed decision rule. No
minimum clinically meaningful effect was fixed in advance, so the intervals should
be presented rather than interpreted against a threshold chosen after seeing them.

The supplementary paired bootstrap on B1 seeds 1 and 2 gives B1-to-B2 differences of
-0.043 (95% interval [-0.273, +0.160]) and -0.049 ([-0.210, +0.095]). Both intervals
include zero. This two-seed supplement does not replace the three-seed main comparison,
and its detectable-effect estimates omit between-seed variability.

The [recorded final runs](../experiments/final/) contain per-run metrics and
bootstrap intervals at visit and subject level. Run `make report` to regenerate the
aggregate table from those records. The vector
[ROC-AUC figure](../results/figures/roc_auc_by_arm.pdf) and
[validation curves](../results/figures/validation_curves.pdf) include B2. The
[ROC-curve figure](../results/figures/roc_curves.png) remains raster and shows B1, PA
and PB only because the other prediction artifacts were unavailable. These generated
figures and tables are committed in the repository.

## 5. Limitations

- **Sample and uncertainty:** the sampled cohort and held-out test set are small.
  The paired table's detectable-effect estimates are lower bounds because they omit
  between-seed variability. Null findings do not rule out smaller effects.
- **Nonrandom exclusions:** the [generated exclusion check](data/exclusion_bias_check.md)
  shows a strong association between orientation-stage exclusions and scanner field
  strength, as well as descriptive age and label differences. Repeated sessions are
  not independent; these descriptive comparisons do not establish causes.
- **Pretraining overlap:** BrainIAC's pretraining corpus includes OASIS datasets.
  Shared initialization does not establish that overlap affects the pretrained arms
  equally. Scores and comparisons involving B1, PA and PB should be interpreted with
  this limitation, not as independent external-test performance. B2 was trained from
  scratch.
- **Tuning:** one tuning seed and a small grid limit confidence in the chosen
  hyperparameters; B1 and PB selected values at the edge of their grids. The grids
  were not expanded after observing test results.
- **Label and generalization:** CDR incorporates cognitive assessment; removing
  cognitive scores from inference does not remove that dependence. This is a
  single-dataset study without external validation and is not a clinical diagnostic
  evaluation.
- **Post-hoc baseline:** B2 was reinstated after B1, PA and PB test results were known.
  It is a single-scan comparator, trained from scratch with a cohort-adapted
  reimplementation; it does not test the longitudinal hypothesis. Its recorded run
  stalled under the shared mixed-precision setting, so its test score should not be
  attributed to the architecture alone. The follow-up diagnostics used training data
  only and do not establish fp32 generalization. Its published scores are not
  controlled baselines for this cohort. The paired supplement covers only two seeds
  because the remaining predictions were not recovered. Do not retrain and read B2's
  test set again without a new dated protocol decision and team agreement.
- **Scope cut:** B3 LongFormer remains unimplemented and is not part of these results.
  Its published scores are not controlled baselines for this cohort. See the dated
  [protocol amendments](protocol/README.md).

## 6. Conclusion and future work

The controlled comparisons did not detect a longitudinal or auxiliary-objective
improvement under the stated criterion. The post-hoc single-scan B2 result had a lower
mean ROC-AUC and wider seed spread than B1, but the available paired supplement is
limited to two seeds and does not establish a reliable difference. Training-only
diagnostics indicate that mixed precision stalled this B2 adaptation; its test result
does not establish that the architecture is inferior. Larger subject-level test
cohorts, independent pretraining and external validation would help distinguish modest
effects from sampling and training variability. Future work could also revisit
registration-target comparison under the corrected pipeline and investigate the
nonrandom scanner-related exclusions before generalizing the findings.

## Sources and reproducibility

- [Cohort definition and accounting](data/cohort-definition.md);
  [exclusion-bias check](data/exclusion_bias_check.md).
- [Experimental protocol](protocol/README.md);
  [evaluation specification](protocol/evaluation.md);
  [failure analysis](failure-analysis.md).
- [Final run records](../experiments/final/);
  [generated paired differences](../experiments/final/paired_differences.md);
  [supplementary B1-to-B2 comparison](../experiments/final/paired_differences_b1_b2.md);
  [tuning selection](../experiments/tuning/selection.json).
- [Generated results tables](../results/tables/results.md) and
  [vector figures](../results/figures/).
- [BrainIAC encoder decision and sources](adr/0011-pretrained-vit-encoder.md);
  [literature survey](survey/literature_sota_survey.md).
