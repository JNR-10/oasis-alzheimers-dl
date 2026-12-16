# Data and preprocessing report draft

This draft covers data acquisition, cohort construction, preprocessing, quality
control, and their limitations. It is intended for team review and integration into
the final report, not as a complete conference paper.

- `data-preprocessing.tex` is a reusable section. The final paper can include it with
  `\input{data-preprocessing}` and merge the entry in `references.bib` into its
  bibliography. Adjust the input path to match the final paper's layout.
- `draft.tex` is a minimal standalone wrapper for reviewing the section. From this
  directory, compile it with `pdflatex draft`, `bibtex draft`, and `pdflatex draft`
  twice. It is not a conference template.
- The OASIS-3 reference was checked against Crossref. The team still needs to verify
  citations for the preprocessing tools and any course-required dataset
  acknowledgement before submission.
- The age, sex, scanner, and education balance table by partition and label is still
  pending. The exclusion-bias analysis does not replace it.

## Project evidence

- [Data access and download inventory](../data/access-log.md): data source, original
  960-session download, metadata inventory, and access restrictions.
- [Label definition](../adr/0004-label-definition-and-target-visit.md) and
  [cohort definition](../data/cohort-definition.md): visit labels, sampling, splits,
  inclusion accounting, and preprocessing exclusions.
- [Preprocessing specification](../protocol/preprocessing.md): the amended stage
  order and effective spacing. The earlier generic order is superseded by the
  November 28 amendment.
- [Registration decision](../adr/0012-registration-target.md),
  [failure analysis](../failure-analysis.md), and
  [exclusion-bias check](../data/exclusion_bias_check.md): QC, the old-code caveat,
  and descriptive exclusion patterns.
- [Recorded B1 runs](../../experiments/final/B1/): held-out subject and target-visit
  counts.

No scans, subject-identifying manifests, or other row-level OASIS data belong in the
repository. This draft uses recorded aggregate information only; it does not rerun
preprocessing or read the test set.
