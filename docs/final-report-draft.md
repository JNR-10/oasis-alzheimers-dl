# Longitudinal MRI Modeling for Cognitive Impairment: Final Report Draft

**Draft for team review.** The cohort accounting, run records, and generated comparison
linked below are the sources of record. Demographic balance by partition and the
qualitative figures still need to be completed before submission.

## Abstract

We compared a single-scan model with two longitudinal models on structural MRI from
OASIS-3. All arms used the same pretrained image encoder, subject-level partitions,
and preprocessing. The longitudinal treatment added temporal attention; the second
treatment added anatomy-guided supervision during training. Neither ablation met the
protocol's criterion for a detectable improvement beyond run-to-run spread. With a
small held-out cohort and wide uncertainty, these findings do not establish that
longitudinal information or anatomy supervision is ineffective. The results are
further limited by nonrandom preprocessing exclusions, overlap between the encoder's
pretraining corpus and OASIS, and the absence of external validation.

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

All three arms used a BrainIAC-pretrained 3D ViT-B/16 encoder. B1 read the target
visit alone. PA used the shared encoder across visits followed by temporal attention
with elapsed time. PB added an anatomy-prediction auxiliary objective during training;
its classification inference path did not require anatomy targets. The two
comparisons are B1 versus PA and PA versus PB. Arms were restricted to the same
longitudinal-eligible cohort to avoid confounding an ablation with a change in cohort.
See the [protocol](protocol/README.md) and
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
[paired differences table](../experiments/final/paired_differences.md) compares
same-seed arms using subject-cluster bootstrap intervals; its estimated detectable
effect accounts for test-sampling variance but not between-seed variation. See the
[evaluation specification](protocol/evaluation.md) and
[failure analysis](failure-analysis.md).

The subject split avoids the direct leakage that can arise when visits of one person
appear in both training and test. Scores may consequently differ from studies using
visit-level splits, but a difference in scores alone does not establish that the split
is its cause.

## 4. Results

Both core ablations were **underpowered, with no detectable improvement under the
pre-registered across-seed criterion**. PA's mean ROC-AUC exceeded B1's, but not
beyond run-to-run spread. PB's mean ROC-AUC did not exceed PA's by that criterion.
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

The [recorded final runs](../experiments/final/) contain per-run metrics and
bootstrap intervals at visit and subject level. Run `make report` to regenerate the
aggregate table from those records. The across-seed range in that table is not a
bootstrap interval. Run `make figures` only where the private prediction artifacts
are available; [PR #49](https://github.com/JNR-10/oasis-alzheimers-dl/pull/49)
proposes committing aggregate figures and tables and is not yet merged.

**Figure placeholders for review:** aggregate ROC-AUC and validation curves; a
registration before/after example and correctly/incorrectly classified examples if
approved images can be shared. Qualitative examples must not expose identifiers or
restricted image data.

## 5. Limitations

- **Sample and uncertainty:** the sampled cohort and held-out test set are small.
  The paired table's detectable-effect estimates are lower bounds because they omit
  between-seed variability. Null findings do not rule out smaller effects.
- **Nonrandom exclusions:** the [generated exclusion check](data/exclusion_bias_check.md)
  shows a strong association between orientation-stage exclusions and scanner field
  strength, as well as descriptive age and label differences. Repeated sessions are
  not independent; these descriptive comparisons do not establish causes.
- **Pretraining overlap:** BrainIAC's pretraining corpus includes OASIS datasets.
  Shared initialization does not establish that overlap affects every arm equally.
  Absolute scores and arm differences should be interpreted with this limitation,
  not as independent external-test performance.
- **Tuning:** one tuning seed and a small grid limit confidence in the chosen
  hyperparameters; B1 and PB selected values at the edge of their grids. The grids
  were not expanded after observing test results.
- **Label and generalization:** CDR incorporates cognitive assessment; removing
  cognitive scores from inference does not remove that dependence. This is a
  single-dataset study without external validation and is not a clinical diagnostic
  evaluation.
- **Scope cuts:** the planned B2 3DSC-TF and B3 LongFormer comparisons were not built
  or trained for these results. Their published scores are not controlled baselines
  for this cohort. See the dated [protocol amendment](protocol/README.md).

## 6. Conclusion and future work

The controlled comparisons did not detect a longitudinal or auxiliary-objective
improvement under the stated criterion. Larger subject-level test cohorts, independent
pretraining and external validation would help distinguish modest effects from
sampling and training variability. Future work could also revisit registration-target
comparison under the corrected pipeline and investigate the nonrandom scanner-related
exclusions before generalizing the findings.

## Sources and reproducibility

- [Cohort definition and accounting](data/cohort-definition.md);
  [exclusion-bias check](data/exclusion_bias_check.md).
- [Experimental protocol](protocol/README.md);
  [evaluation specification](protocol/evaluation.md);
  [failure analysis](failure-analysis.md).
- [Final run records](../experiments/final/);
  [generated paired differences](../experiments/final/paired_differences.md);
  [tuning selection](../experiments/tuning/selection.json).
- [BrainIAC encoder decision and sources](adr/0011-pretrained-vit-encoder.md);
  [literature survey](survey/literature_sota_survey.md).
