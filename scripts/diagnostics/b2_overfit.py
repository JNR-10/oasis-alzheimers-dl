"""Can B2 (3DSC-TF) fit its training data, and under which precision?

Training-only diagnostic behind the B2 failure analysis (report Sec. V-A; summarised on
PR #58). **Reads the training partition only**: validation and test are never loaded,
and nothing here can change a recorded result. It uses the repository's own model,
patch selection (fitted on the whole training partition, as in the recorded runs), loss
and training loop, with early stopping effectively off.

The loader the training loop calls "validation" is a fixed slice of *training*
sequences scored in eval mode, so the ROC-AUC it records measures fit, not
generalisation:

- default: train on a stratified slice of ``--n`` training sequences and score fit on
  that same slice;
- ``--all``: train on the whole training partition and score fit on a fixed stratified
  64-sequence slice of it.

Writes ``history.csv`` and ``summary.json`` to ``--out``, which must lie outside the
repository; both checkpoints (``best.pt`` and ``artifacts/last.pt``) are deleted at the
end. ``summary.json`` records the optimizer
steps that actually ran (``GradScaler`` skips a step whose gradients are not finite),
the first, last and lowest training loss, and the median relative change of a weight.

The four runs behind the report (``OASIS_ROOT`` set; each takes minutes to an hour on
an RTX 2080 SUPER):

    python scripts/diagnostics/b2_overfit.py --out <dir>/amp_on  --amp
    python scripts/diagnostics/b2_overfit.py --out <dir>/amp_off
    python scripts/diagnostics/b2_overfit.py --out <dir>/full_amp_on  --all --amp \\
        --accumulate 4 --epochs 150
    python scripts/diagnostics/b2_overfit.py --out <dir>/full_amp_off --all \\
        --accumulate 4 --epochs 40
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from torch.optim.optimizer import register_optimizer_step_post_hook

from oasis_dl.cli import CONFIG_PATH
from oasis_dl.cli._common import (
    build_model,
    fit_b2_patch_selection,
    make_loader,
    partitioned_sequences,
)
from oasis_dl.models.sota_3dsctf import ThreeDSCTF
from oasis_dl.training.loop import TrainingConfig, pos_weight_from_labels, train
from oasis_dl.training.losses import CombinedObjective
from oasis_dl.training.seed import seed_everything
from oasis_dl.types import Partition

REPO_ROOT = Path(__file__).resolve().parents[2]
FIT_SLICE = 64


def _outside_repo(path: Path) -> Path:
    resolved = path.resolve()
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        raise SystemExit(f"--out must lie outside the repository, got {resolved}")
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="new directory, outside the repo")
    parser.add_argument("--amp", action="store_true", help="mixed precision, as the recorded runs")
    parser.add_argument("--n", type=int, default=32, help="slice size, half per class")
    parser.add_argument("--all", action="store_true", help="train on the whole training partition")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4, help="B2's tuned learning rate")
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    out = _outside_repo(args.out)
    out.mkdir(parents=True, exist_ok=False)

    with initialize_config_dir(config_dir=CONFIG_PATH, version_base=None):
        cfg = compose(config_name="config", overrides=["experiment=sota_3dsctf"])
    seed_everything(args.seed, deterministic=bool(cfg.training.deterministic))

    train_all = partitioned_sequences(cfg)[Partition.TRAIN]

    rng = random.Random(args.seed)
    positives = [s for s in train_all if int(s.label) == 1]
    negatives = [s for s in train_all if int(s.label) == 0]
    subset = rng.sample(positives, args.n // 2) + rng.sample(negatives, args.n - args.n // 2)
    rng.shuffle(subset)
    fit_set = subset
    if args.all:
        subset = list(train_all)
        fit_set = rng.sample(positives, FIT_SLICE // 2) + rng.sample(negatives, FIT_SLICE // 2)

    model, collate = build_model(cfg)
    if not isinstance(model, ThreeDSCTF):
        raise SystemExit("experiment=sota_3dsctf did not build B2")
    fit_b2_patch_selection(model, train_all)

    batch_size = int(cfg.training.batch_size)
    train_loader = make_loader(
        subset,
        collate=collate,
        batch_size=batch_size,
        num_workers=int(cfg.training.num_workers),
        training=True,
        seed=args.seed,
    )
    fit_loader = make_loader(fit_set, collate=collate, batch_size=batch_size, training=False)

    objective = CombinedObjective(
        anatomy_weight=0.0, pos_weight=pos_weight_from_labels(int(s.label) for s in subset)
    )
    config = TrainingConfig(
        max_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=float(cfg.training.weight_decay),
        batch_size=batch_size,
        accumulate_grad_batches=args.accumulate,
        mixed_precision=args.amp,
        early_stopping_metric="roc_auc",
        early_stopping_patience=10**6,
        seed=args.seed,
    )

    steps = [0]

    def count_step(*_: Any) -> None:
        steps[0] += 1

    handle = register_optimizer_step_post_hook(count_step)
    initial = {
        k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()
    }

    start = time.time()
    train(
        model=model,
        train_loader=train_loader,
        val_loader=fit_loader,
        objective=objective,
        config=config,
        output_dir=out,
    )
    handle.remove()

    final = model.state_dict()
    moved = sorted(
        float((final[k].float().cpu() - v.float().cpu()).norm() / v.float().norm())
        for k, v in initial.items()
        if not k.endswith("patch_origins") and float(v.float().norm()) > 0
    )
    with (out / "history.csv").open() as handle_csv:
        history = list(csv.DictReader(handle_csv))
    batches = len(subset) // batch_size
    summary = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "n_train_sequences": len(subset),
        "n_impaired": sum(int(s.label) for s in subset),
        "seconds": round(time.time() - start, 1),
        "optimizer_steps_taken": steps[0],
        "optimizer_steps_expected": args.epochs * -(-batches // args.accumulate),
        "train_loss_first": float(history[0]["train_loss"]),
        "train_loss_last": float(history[-1]["train_loss"]),
        "train_loss_min": min(float(r["train_loss"]) for r in history),
        "fit_roc_auc_last": float(history[-1]["val_roc_auc"]),
        "fit_roc_auc_max": max(float(r["val_roc_auc"]) for r in history),
        "median_relative_weight_change": moved[len(moved) // 2],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # Both checkpoints are OASIS-derived weights and nothing here needs them.
    (out / "best.pt").unlink(missing_ok=True)
    (out / "artifacts" / "last.pt").unlink(missing_ok=True)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
