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

**Default `registration_target`: `within_subject_then_template`.** It is the pre-registered
preference in [`preprocessing.md`](../protocol/preprocessing.md): aligning a subject's visits
to one another directly should leave less misalignment between them than aligning each to the
template on its own, and misalignment between visits is noise the temporal module would have
to see past. The HD-BET comparison below supports retaining this default.

How it works: the subject's first visit that preprocesses successfully becomes the **subject
reference**. After N4 it is rigidly registered (still a full head) to the BrainIAC template
(`temp_head.nii.gz`, 170×206×162, 1 mm LAS) — that template keeps extracranial tissue, so
registration runs **before** HD-BET, matching BrainIAC's published order. The N4 full-head
image and template transform are saved as the reference. Every later visit is rigidly
registered to that reference image, carried onto the template grid through the composite of
the two transforms in a single resampling, then skull-stripped. All of a subject's visits
therefore share one alignment to the template. The volume is then resized to 96³.

## Measurement

**Metric.** For each subject, preprocess every visit under both arms (all other stages
identical, per ADR-0011) and take the mean absolute voxel difference between the earliest and
latest preprocessed volumes, over voxels non-zero in both. Rigid registration cannot remove
atrophy, so the real change between two visits is the same under both arms; what differs is
residual misalignment. **Lower is better.** Both arms are scored on the same visits.

**Rule.** Keep `within_subject_then_template` if its pooled mean is at most 1% above
template-only (a tie keeps the pre-registered default); otherwise switch to `template`.
`python -m oasis_dl.cli.compare_registration` applies the rule and writes
`${OASIS_ROOT}/manifests/registration_study/registration_comparison.json` (gitignored).

**Subjects.** Multi-visit subjects from the **train partition only**, so the choice never looks
at validation or test subjects. They are listed one per line in
`${OASIS_ROOT}/manifests/registration_study/subjects.txt`, outside git.

**Brain extraction.** HD-BET, as in production. The dev threshold strip
(`OASIS_ALLOW_DEV_SKULL_STRIP=1`) is not a valid basis for this decision.

For each visit the comparison performs orientation and N4 once, then supplies the same
corrected image to both registration arms. Registration and all later stages remain
independent. The full preprocessing pipeline still performs these stages per visit.

| | Value |
|---|---|
| Subjects compared | 10 train-partition subjects, 73 paired visits |
| Pooled mean, template-only | 0.9658 |
| Pooled mean, within-subject → template | 0.8799 |
| Outcome | Keep `within_subject_then_template` |

The comparison completed on 2026-11-28 with CUDA HD-BET and the development
fallback disabled. The metric measures inter-visit image differences, not clinical
progression; it does not replace visual QC.

### First pilot, not used, 2026-11-27

A first pilot ran on two subjects with the dev threshold strip and gave template-only 0.666
and within-subject → template 1.063. Under the rule above that favours template-only, but the
within-subject arm was implemented wrongly at the time: each later visit was registered to the
earliest visit's finished, z-scored 96³ volume, and the result was then registered to the
template again from scratch, which discarded the visit-to-visit alignment and resampled the
volume three times. The pilot therefore says nothing about either method and is recorded only so it is not
mistaken for evidence.

## Consequences

- `configs/data/oasis3_longitudinal.yaml` keeps `registration_target:
  within_subject_then_template`.
- The comparison preceded the full preprocessing pass (#15), because the choice changes
  every preprocessed volume.
- `oasis_dl.cli.preprocess` saves each subject's reference under
  `${OASIS_ROOT}/preprocessed/<subject>/_reference/`.

## Note, 2026-11-30 — measured with the old registration

The comparison above ran before a registration bug was found and fixed (PR #43): the
rigid registration started from the centre of the image box rather than the head, and
took steps in radians and millimetres as if they were one unit, so heads placed
off-centre in their field of view could come out rotated while every stage reported
success. Both arms used that same registration, so the comparison was like for like,
but its numbers describe the old code and were not re-measured with the fix, for
schedule reasons. The decision stands on the pre-registered preference stated above;
the table is not evidence about the fixed pipeline.

