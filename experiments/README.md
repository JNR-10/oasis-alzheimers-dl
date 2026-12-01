# Experiment records

One directory per run, written by Hydra: `experiments/<experiment>/<timestamp>/`.

Each holds the resolved config, `provenance.json` (git commit, dirty flag, seed,
library versions, GPU, manifest path), logs, and metrics. Artifacts — checkpoints,
predictions — are gitignored; the record is what stays.

A result whose configuration cannot be recovered does not go in the report
(ADR-0008). A run made on a dirty checkout is fine while exploring and disqualifying
for a reported number, because the code that produced it no longer exists anywhere.

## Tuning and final runs

`configs/sweep.yaml` lists each arm's tuning grid and the final seeds. Run these three
steps in order, from a clean checkout of one commit, on the training machine:

```bash
make tune            # each arm's candidates on validation; writes tuning/selection.json
make final           # each arm's chosen setting, once per final seed
make evaluate-final  # reads test once per final run; only when everything above is done
make report          # results table from experiments/final
make figures         # PNGs in results/figures
make compare         # paired arm differences: experiments/final/paired_differences.{md,csv}
make sweep-status    # what is done, at any point
```

`make figures` and `make compare` read the test predictions, which never leave the
training machine. Run both, and commit `paired_differences.{md,csv}` (numbers only),
before the data is deleted: neither can be rebuilt afterwards.

If a step crashes, run the same command again: finished runs are skipped and an
unfinished run resumes from its `artifacts/last.pt`. Extra Hydra overrides go in
`SWEEP_ARGS` (for example `SWEEP_ARGS="--override training.num_workers=8"`) and must be
the same for all three steps.

Layout: `experiments/tuning/<arm>/<setting>/` for tuning candidates,
`experiments/final/<arm>/seed<k>/` for final runs.
