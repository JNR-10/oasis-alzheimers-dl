# Data Access Log

OASIS-3 access status, tracked here rather than remembered.

**Status: access confirmed.** The team reported both OASIS-2 and OASIS-3 reachable on
2026-11-22. A team member confirmed that the approval date below comes from the
approval email; the access report date is not the approval date.

## Part 0 — externally-owned RTX 5090 (issue #38)

Issue #38 gates any OASIS data on the externally-owned RTX 5090 referenced in issue
#15 behind this entry. Until it was recorded here, only synthetic data, code, and the
BrainIAC checkpoint were permitted on that machine.

| Field | Value |
|---|---|
| Machine | externally-owned RTX 5090 referenced in issue #15 |
| Authorized by | Mohit Manoj Barade, 2026-11-28 |
| Team decision | Proceed, decided by JNR-10 (project lead): treated as equivalent to renting a GPU, used only by Mohit, with all OASIS data erased once training is done |
| Data Use Agreement check | checked 2026-11-29 by JNR-10 against the OASIS Data Use Agreement (July 2025 terms). It does not mention computers owned by someone else. Clause 4 requires storage on secure, access-controlled systems that only the User authorized under the agreement can access; clause 3 bars sharing the data with any third party without written permission from OASIS. The team proceeds on the project lead's decision, on condition that the machine's owner cannot access the data (isolation row below). Not confirmed with OASIS |
| Isolation (the machine's owner cannot access the data) | confirmed by Mohit Manoj Barade, 2026-11-28 |
| Physical OASIS data on this machine as of this entry | none |
| Physical OASIS data on this machine, 2026-11-29 (QC pilot) | one subject's scans (2 visits) for a QC pilot, not the full cohort |
| Physical OASIS data on this machine, 2026-11-29 (advisor transfer) | `oasis3_preprocess_994.zip` — see transfer record below |
| Deletion commitment | Mohit Manoj Barade will delete all OASIS data from this machine once training is done, and no later than project end; the deletion date is to be logged here when it happens |

**Transfer, 2026-11-29.** `oasis3_preprocess_994.zip` (10.12 GiB, 2,990 entries: a
cohort manifest, 994 sessions of T1w scans under their OAS3#### subject ids, the
BrainIAC template, and a preprocessing readme) was downloaded from a Google Drive
link outside the OASIS-3 portal, provided by Mohit's advisor. Stored outside the
repository at a path recorded in `.env`, not in git. Authorized by Mohit Manoj
Barade, 2026-11-29, who accepted responsibility for this transfer explicitly. The
Data Use Agreement check above covers whether this machine may hold OASIS data at
all; it does not separately examine whether an advisor redistributing preprocessed
OASIS-3 data this way, outside the portal, is itself within the DUA's terms on
sharing with a third party (clause 3) — that question has not been checked.

## OASIS-3

| Field | Value |
|---|---|
| Application submitted | 2026-11-05 |
| Submitted by | Mohit Manoj Barade |
| Approval received | **granted** — 2026-11-09 |
| DUA accepted on | 2026-11-09 |
| Download completed | 2026-11-25 — 960-session T1w list only |
| Local storage path | recorded in `.env`, not in git |
| Approximate size on disk | T1w files: 14.77 GiB; total download: _tbd_ |

**Download scope:** The downloaded scan folders contain T1-weighted MRI only; no PET
or CT image files were found. The supplied metadata archive also contains PET and CT
metadata spreadsheets, not PET or CT imaging volumes.

On 2026-11-25, the local T1w download contained 1,435 scans in 960 sessions from
the supplied session list. The completion date is based on local download folder
creation timestamps. All 1,435 scans decompressed and passed basic NIfTI header and
payload-size checks; this is not visual quality control. A FreeSurfer measurements
spreadsheet was restored from the supplied archive; 912 of those sessions have a
non-quarantined matching row.

The selection method and creator of the 960-session list are unknown. The list is
sorted, but its order does not establish how its 300 subjects were selected. This
download is not the ADR-0010 subject sample and has not been label-balanced.

The FreeSurfer spreadsheet has left and right hippocampus, lateral ventricle and
entorhinal volume columns, plus `IntraCranialVol`. All seven columns contain positive
numeric values in all 2,681 spreadsheet rows. The OASIS imaging dictionary identifies
`IntraCranialVol` as an intracranial volume measure. FreeSurfer's
[documentation](https://surfer.nmr.mgh.harvard.edu/fswiki/MorphometryStats) says its
estimated total intracranial volume (eTIV) is the same measure called `IntraCranialVol`
in versions before 5.2. The supplied dictionary does not independently confirm the
spreadsheet column's mapping to that FreeSurfer measure.

An unlabeled inventory of the available OASIS-3 MRI metadata contains 1,376 subjects,
2,832 T1w sessions and 4,116 T1w scan metadata entries. Of these, 960 sessions and
1,435 distinct scans are currently present on disk. The FreeSurfer spreadsheet has
matching entries for 2,677 T1w sessions, including 2,675 with a non-quarantined QC
status. These are metadata and file-presence counts, not a training cohort or a
source-side completeness check. The subject-identifying inventory stays outside git.

The sampling pool is the full OASIS-3 inventory, subject to eligibility under
ADR-0010. After the label rule is accepted in #13, #14 draws the planned fixed,
label-stratified sample. Scans already on disk will be reused where sampled; the
remaining sampled scans can be downloaded after sampling. Sessions with multiple scans
are collapsed to one by the cohort builder (lowest run number, tie-broken by filename);
scan selection is no longer open. No partitions have been drawn here.

**Cohort built 2026-11-27, first draw discarded.** Under ADR-0004's 180-day rule,
1,295 subjects have at least one labeled T1 visit and 600 have two or more. The first
run drew the sample from the 1,295 rather than ADR-0010's pool of 600; it was discarded
before any preprocessing or training. The sample (seed `20261122`) and partitions
(seed `42`, 0.60/0.20/0.20) were redrawn from the 600 the same day. Counts are recorded
in [`cohort-definition.md`](cohort-definition.md); the manifest itself is gitignored and
lives under `${OASIS_ROOT}/manifests/`. Preprocessing (#15) has not run, so
post-preprocess visit counts remain open.

**What is preprocessed:** the sampled subjects only
([ADR-0010](../adr/0010-subsampled-cohort-and-reduced-resolution.md)), never the whole
download. Preprocessing is the dominant one-time CPU cost in the project and the sample
is what bounds it. Sample first, then preprocess — the reverse order spends the cost
this decision exists to avoid.

## OASIS-2

| Field | Value |
|---|---|
| Access | **granted** — _date to fill in_ |
| Role | Declared fallback ([ADR-0003](../adr/0003-oasis3-primary-oasis2-fallback.md)) |
| Size on disk | ~18 GB (`OAS2_RAW_PART1.tar.gz` 10 GB + `PART2` 8 GB) |

Access being in hand does **not** make OASIS-2 a second cohort to combine with the
primary one. The XNAT Central documentation states the OASIS datasets should not be
combined, because subjects may overlap across studies. OASIS-2 replaces OASIS-3 if the
fallback fires; it never supplements it, and it is not an external validation set for a
model trained on OASIS-3.

## Fallback trigger

[ADR-0003](../adr/0003-oasis3-primary-oasis2-fallback.md) makes the fallback to OASIS-2
a declared event. If it fires, record here: the date, the cause, who decided, and what
scope changed. The report then names the fallback rather than presenting OASIS-2 results
as the original plan.

| Field | Value |
|---|---|
| Fallback triggered | no |
| Date | — |
| Cause | — |

Access is no longer the reason this might fire. With both datasets in hand the remaining
trigger is cohort viability: if too few OASIS-3 subjects have two or more usable,
labelled T1 visits, the question cannot be asked on it regardless of access.

## Why this file exists

The feasibility audit names the project's dominant failure mode as an over-scoped plan
that cannot secure data in time. That risk has now closed; the compute budget replaced
it as the binding constraint, which is what ADR-0010 answers. A date in a file is harder
to lose than a date in a conversation.
