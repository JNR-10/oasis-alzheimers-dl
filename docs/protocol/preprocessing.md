# Preprocessing Specification

One pipeline, applied identically to every arm. A difference in preprocessing between
arms would confound the ablations, so the pipeline is fixed before the first run and
its version is recorded with every result.

## Stages

| # | Stage | Purpose |
|---|---|---|
| 1 | Orientation standardization | Put every scan in a canonical axis order |
| 2 | Bias-field correction | Remove low-frequency intensity drift from the scanner |
| 3 | Brain extraction | Remove non-brain tissue |
| 4 | Registration | Bring scans into a common frame so voxel positions are comparable |
| 5 | Resampling | Common isotropic voxel size |
| 6 | Crop / pad | Fixed input dimensions |
| 7 | Intensity normalization | Comparable intensity scale across scans |

Stage order is load-bearing: bias correction before brain extraction (the field biases
the extraction), extraction before registration (non-brain tissue misleads the
alignment).

## Registration target

Open decision. Two options with different implications for the longitudinal arm:

**Each scan to a common template.** Simple and uniform. Risks absorbing real
within-subject atrophy into the registration itself — if every scan is warped to the
same template, the change the temporal module is meant to detect may be partly removed.

**Within-subject rigid alignment, then the subject to a template.** Preserves
within-subject change, which is the signal of interest. More steps, more failure modes.

The second is preferred on the reasoning above, but the choice is confirmed empirically
on a held-out handful of subjects before the cohort is processed. Settle it before
freezing the cohort and record the outcome as an ADR.

## Failure handling

Preprocessing failures silently change the cohort, which is how a pipeline quietly
turns into a different experiment. Therefore:

- Every stage reports success or failure per session, and failures are written to the
  manifest rather than dropped.
- A session that fails any stage is excluded by inclusion rule 2 and counted in
  [`../data/cohort-definition.md`](../data/cohort-definition.md).
- Visual QC on a random sample after the first full run, and on every failure. An
  automated pipeline over medical images that nobody has looked at is not validated.

## Augmentation

Conservative and training-only: small rotations, translations, scaling, and mild
intensity perturbation. Deliberately modest — aggressive spatial augmentation on
structural MRI can destroy the atrophy signal the task depends on.

For a longitudinal sample, the **same** spatial augmentation is applied across a
subject's visits. Augmenting each visit independently injects apparent anatomical change
between visits, which is exactly the signal the temporal module is trying to read.

---

## Amendment, 2026-11-29 — checkpointed runs

Stage checkpoints are enabled by default for `compare_registration` and `preprocess`.
Set `OASIS_PREPROCESS_CHECKPOINTS=0` to disable them. Completed stages are saved locally
under the study's `_checkpoints` directory or under each subject's `preprocessed`
directory. The preprocessing manifest is updated atomically after each visit.
Rerun the same command with the same settings after an interruption: completed
stages are verified and reused, and an interrupted stage runs again. Saved subject references are restored
when necessary. Keep only one run using a checkpoint directory at a time.

Checkpoints include raw-derived images and identifiers. Keep them on approved local
storage, never in Git, and allow substantial free disk space. Reuse checks file hashes,
pipeline source, configuration, template, reference and several library versions.
Keep the HD-BET installation, its weights and the rest of the environment unchanged;
not every external dependency or weight file is fingerprinted. Incompatible or damaged
checkpoints fail explicitly; use a fresh study or `OASIS_ROOT` rather than mixing them.
If an early visit fails after registration and a later visit becomes the subject
reference, a resume restores the later visit's saved reference, as a fresh run would. If
the failed visit succeeds on the rerun instead (a transient failure), it becomes the
reference, the subject's later checkpoints no longer match, and the run stops rather than
mix references: delete that subject's `_checkpoints` and rerun.
Completing or resuming preprocessing does not replace visual QC.

---

## Amendment, 2026-11-28 (later) — BrainIAC order: register before strip

BrainIAC's published `mri_preprocess_3d_simple.py` registers full heads to
`temp_head.nii.gz` **first**, then runs HD-BET. Our template mid-slices show
extracranial tissue (it is a head atlas, not a brain atlas). Matching a stripped brain
to that template is the wrong problem. Stage order is therefore:

**orient → N4 → register (to `temp_head`) → HD-BET → resize 96³ → z-score.**

The older "extract before register" line above remains as the generic rationale that
applied before ADR-0011 fixed the template; it does not apply to this template.

HD-BET 2.0.1 also requires `-o` to end with `.nii.gz` (a bare stem raises
`AssertionError` and writes nothing). The pipeline passes a `.nii.gz` path.

---

## Amendment, 2026-11-28 — registration target proposed, voxel size measured

[ADR-0012](../adr/0012-registration-target.md) proposes keeping
`within_subject_then_template`, and fixes how it works: each subject's first successfully
preprocessed visit becomes the subject reference, every later visit is rigidly registered to
it, and each visit reaches the BrainIAC template through the composite transform in a single
resampling before the resize to 96³. The registration target stays open until the ADR's
comparison runs on train-partition subjects with HD-BET, and that comparison runs before the
full preprocessing pass.

Effective voxel spacing after resize is **anisotropic**, measured from the BrainIAC template
header and 96³ output:

| Axis | mm per voxel |
|---|---:|
| x | 1.7708333333333333 |
| y | 2.1458333333333333 |
| z | 1.6875 |

These values are also set in `configs/data/oasis3_longitudinal.yaml` as `voxel_size_mm`.

---

## Amendment, 2026-11-22 — the encoder fixes the resampling target

[ADR-0011](../adr/0011-pretrained-vit-encoder.md) makes the shared encoder a ViT-B/16
initialized from BrainIAC's self-supervised weights. Pretrained weights only help when
the input resembles what they were fitted on, so stages 3–5 above are no longer free
choices:

| # | Stage | Was | Now |
|---|---|---|---|
| 3 | Brain extraction | any method | **HD-BET**, as BrainIAC used |
| 4 | Registration | to a template of our choosing | **rigid, to the BrainIAC template** (1 mm, LAS, 170×206×162) |
| 5 | Resampling | to a common isotropic voxel size | **resize the registered volume to 96³** |

Stage 2 remains bias-field correction, now specifically N4.

**Stage 5 is no longer isotropic.** The template is 170×206×162, so resizing it to a
cube scales each axis differently and the effective voxel is anisotropic. That is why
`configs/data/oasis3_longitudinal.yaml` carries `voxel_size_mm: _tbd_` rather than the
`2.0` it held before: the real figure comes from the template header in #15, and `2.0`
would have been a plausible number that nothing produces.

**What does not change.** The output is still 96³, so ADR-0010's compute argument holds
and nothing downstream moves. The stage order and the failure-handling rules above are
unchanged. And the open question under *Registration target* is untouched: ADR-0011
fixes *which* template, not whether a subject's visits are aligned to one another
before the subject is aligned to it. Registering each scan independently can still
absorb the within-subject atrophy the temporal module exists to read, so that remains
#16's question to settle empirically.
