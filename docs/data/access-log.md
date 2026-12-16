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
| Physical OASIS data on this machine, 2026-11-29 | one subject's scans (2 visits) for a QC pilot, not the full cohort |
| Deletion commitment | Mohit Manoj Barade will delete all OASIS data from this machine once training is done, and no later than project end; the deletion date is to be logged here when it happens |
| Deletion performed | OASIS data deleted from this machine on 2026-12-02, confirmed by Mohit Manoj Barade on 2026-12-10. Access to the machine has since ended |

## Part 0b — RTX 2080 SUPER (replacement GPU machine)

The Part 0 machine is no longer accessible. Work continues on the RTX 2080 SUPER, a different
machine reached over an SSH tunnel under a new account. It is a different host from the Part 0 machine.

| Field | Value |
|---|---|
| Machine | RTX 2080 SUPER, a different host from Part 0, reached over an SSH tunnel |
| Authorized by | all teammates agreed on 2026-12-10; recorded here by Mohit Manoj Barade |
| Basis | the Part 0 team decision and Data Use Agreement check above, applied under the same condition: only the DUA signer uses the machine and nobody else can access the data. The agreement's terms were checked against the Part 0 question only, and this entry does not add a separate check of the new machine's ownership. The isolation part of this condition is settled by the team decision row below. Not confirmed with OASIS |
| Isolation (nobody else can access the data) | partly. Checked 2026-12-10: the OASIS data directory is readable by its owner's account only (mode 700), so the machine's other user accounts cannot open it, and no OASIS-derived file sits outside it. The machine is shared and institutionally administered: other accounts exist on it, and its administrators have root access, which file permissions do not restrict. So "only the DUA signer uses the machine" in the basis row does not hold as written; whether owner-only permissions meet clause 4 is a team decision, recorded in the next row. Not confirmed with the machine's administrators or with OASIS |
| Team decision on isolation | decided 2026-12-12 by JNR-10 (project lead). The RTX 2080 SUPER is an institutional machine, and per the project lead the institution permits it to be used with the team's preprocessed OASIS data. Owner-only permissions on the data directory are accepted as the access control clause 4 asks for, and the machine may be used for all remaining work on this project, including the B2 and B3 baselines. The deletion commitment below still applies. Not confirmed with OASIS |
| Scope of use | decided 2026-12-12 by JNR-10 (project lead), so that no remaining step is blocked. **Work:** everything the project still needs, including training, tuning and test evaluation of every arm (B1, PA, PB, B2, B3), re-running preprocessing or the anatomy targets, B3's flow fields, figures and failure analysis. **Data:** any further OASIS-3 data that work needs may be copied to the machine, including raw T1 scans and the FreeSurfer and clinical spreadsheets; each copy is logged in this table with its date and contents. **Derived files:** checkpoints, prediction files, logs and flow fields may be written anywhere under the same account, as long as only that account can read them, and they are deleted with the data. **Unchanged:** nothing OASIS-derived goes into git or leaves the machine except aggregate numbers and figures, and the deletion commitment below still applies. Not confirmed with OASIS |
| Physical OASIS data on this machine as of this entry | copied 2026-12-10 by Mohit Manoj Barade from his backup: the final preprocessed handoff archive and its unpacked contents (preprocessed volumes for 924 of the 994 sampled sessions, the post-preprocessing cohort manifest, and preprocessing run logs with QC montages), plus the anatomy-target sidecar built from the FreeSurfer spreadsheet. No raw scans and no FreeSurfer spreadsheet. The BrainIAC checkpoint is also there; it is not OASIS data |
| Deletion commitment | Mohit Manoj Barade will delete all OASIS data from this machine when the work that needs it is done, and no later than project end; the deletion date is to be logged here when it happens |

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

**Two metadata files added 2026-12-01, for the exclusion bias check only.**
`OASIS3_MR_json.csv` (per-scan acquisition metadata, including scanner model and field
strength) and `OASIS3_UDSa1_participant_demo.csv` (per-visit age, from UDS Form A1) were
retrieved from the team's shared Drive folder (the same `CMPE-258-Project-Data` archive
the FreeSurfer spreadsheet came from), under its `scans/MRI-json-MRI_json_information/`
and `scans/UDSa1-Form_A1__Subject_Demographics/` subfolders respectively. Used only to
check whether the 70 sessions rejected at the `orient` stage (rule 4a,
[`cohort-definition.md`](cohort-definition.md)) lean toward a particular scanner, age,
or label — see `docs/failure-analysis.md` §5 and `scripts/bias_check.py`. Not used for
anything else; neither file is part of the training pipeline's data contract.

**Second use, added 2026-12-15: the cohort balance table.** The same two files, copied
to the RTX 2080 SUPER under `<OASIS_ROOT>/metadata/` (inside the access-controlled
OASIS tree), were also used by `scripts/cohort_balance.py` to report age and scanner by
partition and label (`docs/data/cohort_balance.{md,csv}`, numbers only). Still not part
of the training pipeline: no model reads them.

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
