# Cohort Definition

**Filled 2026-11-27 from the redraw** (`python -m oasis_dl.cli.build_cohort` against
`OASIS_ROOT`, manifest under `${OASIS_ROOT}/manifests/oasis3_cohort.csv`). It is the
human-readable counterpart to the machine-readable manifest; if the two disagree, the
manifest is what ran and this file is wrong.

**First draw discarded, 2026-11-27.** That run drew the 300-subject sample from all
1,295 subjects with one or more labeled visits, against ADR-0010's pool of subjects
with two or more; its visit-count table showed 144 of the 300 with a single eligible
visit. It was discarded before any scan was preprocessed and before any model was
trained, so no result could have influenced it. The discarded manifest is kept locally
as `oasis3_cohort.discarded-2026-11-27.csv` (outside git). The sample and the
partitions were redrawn from the two-or-more pool with the same seeds
(`sample_seed=20261122`, `split_seed=42`).

Counts below are **pre-preprocessing**: the manifest freezes the sampled subject list
and the eligibility audit before any scan is processed (ADR-0010). Fields that depend
on preprocessing survival remain `_tbd_` until the manifest is re-frozen after #15;
rule 4 is filled in from the #15 run's stage log.

## Inclusion rules

Each rule is checkable and reports how many sessions it removed. A rule that cannot be
stated as a check does not belong here.

| # | Rule | Sessions removed |
|---|---|---|
| 1 | Session has a usable T1-weighted scan | 0 (the source emits T1w sessions only; 4,116 T1w scan rows collapse to 2,832 sessions) |
| 2 | A clinical assessment exists within the admissible gap (ADR-0004) | 0 removed — 382 sessions have no CDR within 180 days and become **context visits** (`label=None`), not removed |
| 3 | Subject survives the ADR-0010 subject sample | 1,838 (sessions of the 300 non-sampled subjects from the 600-subject pool, plus sessions of subjects outside the ≥2-labeled pool) |
| 4 | Scan passes preprocessing without failure | 70 (#15 complete, run `20261130T043852Z`). Every one of the 70 failed at the `orient` stage (rule 4a below); no session failed at any later stage. |
| 4a | Raw scan is usable: its NIfTI header states an orientation (`qform_code` or `sform_code` nonzero), it is a 3D volume at least 32 voxels along every axis, and no voxel side is coarser than 3 mm | **Confirmed from the run's `stage_results.jsonl`: 70 sessions rejected at `orient`, by reason — 69 "no orientation in header", 1 "voxel size ... coarser than 3.0 mm".** The pre-run header scan's count of 71 (69 orientation + 1 single 2D slice + 1 with 12 mm slices) double-counted one session against two separate anomalies; the run confirms it is one file, rejected once, for its coarse voxel size. Decided before any training run, independent of labels. Rejected at the `orient` stage as `preprocessing_failed:orient`. Of the 70, 14 sessions are in test, 46 in train and 10 in validation. **Confirmed for the 70** (the header scan's figure, 13, was for the 69): 16 subjects drop below two eligible target visits (13 train, 3 validation, 0 test). No test subject is affected, so every arm is still evaluated on the same 60 test subjects. |
| 5 | Subject retains at least one eligible target visit | 0 additional sessions — every session rule 5 would touch was already removed by rule 4. But **7 subjects (5 train, 2 validation, 0 test) have zero eligible target visits left**, a strict subset of the 16 in rule 4a: they are in the 300-subject sample and in no partition's usable data, so they contribute nothing to either arm despite being counted as sampled. |

Rule 3 sits **before** rule 4 on purpose. Sampling precedes preprocessing, so sessions
removed by the sample are never processed at all — that ordering is where the project's
compute saving comes from. Sessions dropped by rule 3 are recorded as sampled-out, not
as preprocessing failures; conflating the two would make the pipeline look like it was
failing on hundreds of scans it never touched.

The longitudinal arm additionally requires subjects with two or more eligible visits.
That subset is reported separately, because the single-scan and longitudinal arms must
be compared on the **same subjects** or the first core ablation confounds the
architecture change with a cohort change.

## Subject sample (ADR-0010)

Drawn once, stratified by label, before partitioning. Recorded here and in the manifest.
The pool is subjects with **≥2 labeled** T1 visits (`sampling_pool` /
`min_visits_for_longitudinal: 2`).

| Field | Value |
|---|---|
| Subjects with ≥1 labeled T1 visit (not the pool) | 1,295 |
| Eligible subjects before sampling (≥2 labeled T1 visits) | 600 |
| `max_subjects` | 300 |
| Sample seed | 20261122 |
| Drawn on | 2026-11-27 |
| Label balance before sampling | 458 cognitively normal / 142 impaired |
| Label balance after sampling | 229 cognitively normal / 71 impaired |

The two balance rows exist so a drift between them is visible rather than assumed away.

## Resulting cohort

Visit and label counts at visit level are pre-preprocessing; they are finalized after
#15.

| | Subjects | Target visits (pre-preprocess) | Impaired (subject-level) | Cognitively normal (subject-level) |
|---|---|---|---|---|
| Train | 180 | 515 | 43 | 137 |
| Validation | 60 | 182 | 14 | 46 |
| Test | 60 | 204 | 14 | 46 |
| **Total** | 300 | 901 | 71 | 229 |

## Visit-count distribution

How many visits each sampled subject has (within the sampled 300, pre-preprocessing).
A visit counts here if it appears in any of the subject's sequences, so context visits
count alongside labeled ones; the ADR-0010 pool, by contrast, counts labeled visits
only. This distribution decides whether the temporal module has anything to learn
from: a cohort that is overwhelmingly single-visit cannot support a longitudinal claim
regardless of architecture.

| Visits (labeled + context) | Subjects (sampled, pre-preprocess) |
|---|---|
| 2 | 134 |
| 3 | 72 |
| 4+ | 94 |

No sampled subject can have fewer than two: the pool requires two labeled visits.

## Cohort balance

Age, sex, scanner, and education by partition and by label. Reported so that a
difference between arms can be checked against a difference in who is in them. Where
a covariate correlates with the label, it is named as a candidate shortcut rather than
presented as disease signal. Generated by `scripts/cohort_balance.py` from the frozen
manifest, the UDSa1 age extract and the MR JSON scanner fields:
[`cohort_balance.md`](cohort_balance.md) (numbers only, no identifiers). The unit is the
target visit, the unit every arm is scored on.

- **The partitions are balanced.** Mean age at the target visit is 70.6 (train), 70.7
  (validation) and 71.0 (test). Impaired target visits are 12.0%, 11.4% and 15.6%.
  Nearly all target visits (98–99%) were scanned at 3T.
- **Age leans with the label, so it is a candidate shortcut.** In every partition,
  impaired target visits are 5–7 years older on average than cognitively normal ones
  (train 76.8 vs 69.7, validation 75.4 vs 70.0, test 75.5 vs 70.2). A model can score
  above chance from brain ageing alone, and that is not evidence it detects impairment.
- **Field strength leans with the label, but only a little.** Every 1.5T target visit
  (Avanto, Sonata: 14 in all) is cognitively normal, and every impaired one is 3T. With
  14 of 843, this is too few to drive a result, but it is noted.
- **Sex and education are not reported.** Neither is in the metadata extracts
  available to the project.

## Partition seed

Partitions are drawn once with a recorded seed and never redrawn. Record it here and in
the manifest.

| Field | Value |
|---|---|
| Seed | 42 |
| Drawn on | 2026-11-27 |
| Ratio (train/val/test) | 0.60 / 0.20 / 0.20 |
