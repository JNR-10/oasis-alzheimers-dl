---
status: accepted
date: 2026-11-27
---

# Within-subject registration before the BrainIAC template

[ADR-0011](0011-pretrained-vit-encoder.md) fixed *which* template rigid registration targets.
Issue [#16](https://github.com/JNR-10/oasis-alzheimers-dl/issues/16) asked whether each visit
should go to that template independently, or whether a subject's visits should be aligned to
one another first.

## Decision

**Default `registration_target` stays `within_subject_then_template`.** Visits are rigidly
aligned to the subject's earliest on-disk visit in chronological order, then rigidly aligned
to the BrainIAC template (`temp_head.nii.gz`, 170×206×162, 1 mm LAS), then resized to 96³.

## Measurement (pilot on on-disk multi-visit subjects)

The comparison ran on the four subjects named in #16 that were planned for the pilot. Raw T1w
was present for three of them; OAS30013 had no on-disk visits at measurement time.

**Metric.** For each subject with at least two visits, preprocess earliest and latest visits
under both registration arms (all other stages identical per ADR-0011). Report the mean
absolute voxel intensity difference between the two registered 96³ volumes, masked to voxels
positive in both visits. Higher values mean more within-subject intensity change survived
registration — the signal the longitudinal arm needs.

**Local environment caveat.** HD-BET was not on `PATH` for this pilot; brain extraction used
the dev-only otsu fallback (`OASIS_ALLOW_DEV_SKULL_STRIP=1`). Production cohort preprocessing
must not use that path; it is recorded here so the pilot is not mistaken for a validated QC run.

| Subject | On-disk T1w visits | MAE template-only | MAE within-subject → template |
|---|---:|---:|---:|
| OAS30013 | 0 | _n/a_ | _n/a_ |
| OAS30072 | 2 | 0.329 | 0.996 |
| OAS30073 | 3 | 1.003 | 1.129 |
| OAS30080 | 2 | _n/a_ (pilot run incomplete) | _n/a_ |

**Pooled mean over subjects with both arms (OAS30072, OAS30073):** template-only **0.666**,
within-subject → template **1.063**. Within-subject alignment preserved more inter-visit
difference on this measure.

The pilot is incomplete for OAS30080 and absent for OAS30013, so the margin is directional
rather than definitive. It supports — and does not overturn — the pre-registered preference for
within-subject-then-template when the empirical tie-break rule is applied (weak/tied → keep
within-subject).

**Recorded artifact:** `${OASIS_ROOT}/manifests/registration_study/registration_comparison.json`
(gitignored).

## Amendment, 2026-11-28 — accept pilot; HD-BET confirm on cohort GPU

The redrawn ADR-0010 sample now has raw T1w on disk for all 994 sessions. Re-running the
registration comparison on this Mac with production HD-BET is not available (`hd-bet` is not
on PATH here; the cohort pass is planned on Niru's RTX 4070). The Otsu-strip pilot above is
therefore accepted as the empirical record for locking `registration_target` before #15, with
the same caveats already stated.

If a HD-BET re-run on the cohort machine reverses the pooled MAE ordering, amend this ADR
before treating the full preprocess as authoritative — do not silently switch the default.

## Consequences

- `configs/data/oasis3_longitudinal.yaml` keeps `registration_target: within_subject_then_template`.
- `oasis_dl.cli.preprocess` passes the earliest successfully preprocessed visit as the within-subject
  reference when chaining subjects' sessions.
- Production #15 must use HD-BET (not the dev Otsu fallback).