# Scripts

One-off operational scripts: downloads, cohort inspection, figure regeneration, QC
montages.

Pipeline stages are **not** here — those are Hydra entrypoints under
`src/oasis_dl/cli/`, reachable through `make`. A script that starts composing configs
or training a model belongs in the package, where it can be imported and tested.

`diagnostics/` is the one exception: one-off checks that compose the B2 config and
train it on training data only, to explain a recorded result (report Sec. V-A). They
never read validation or test, never write inside the repository, and never produce a
number that goes into a results table.
