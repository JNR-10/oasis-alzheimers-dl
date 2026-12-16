"""Where do B2's gradients stop being finite under mixed precision?

Training-only diagnostic behind the B2 failure analysis (report Sec. V-A; summarised on
PR #58). **Reads the training partition only**: one batch of four training sequences,
on a freshly built B2 with the recorded runs' patch selection (fitted on the whole
training partition). Writes nothing to disk.

The batch is backpropagated under autocast at loss scales 65536, 1024 and 1, then in
fp32. For each, it prints the loss, how many parameters received non-finite
gradients, and the largest gradient arriving at each layer of the per-patch CNNs
(``grad_output``), which is where the growth through the stem shows. In-place ReLUs
are switched to out-of-place so backward hooks can be attached; that changes no value.

The loss here is unweighted (``pos_weight=None``), whereas the recorded runs weighted
the impaired class by the training partition's normal-to-impaired ratio (about 7.35 on
target visits). That weight only multiplies the impaired-class terms, so it can enlarge
gradients by up to that factor but never shrink them: in the recorded setting the
overflow against fp16's maximum of 65,504 can only be worse than shown here.

Needs CUDA and ``OASIS_ROOT``. ``--no-deterministic`` turns off cuDNN's deterministic
mode, to check that the result does not depend on it.

    python scripts/diagnostics/b2_amp_gradients.py
"""

from __future__ import annotations

import argparse
import math
import random
from collections.abc import Callable
from typing import Any

import torch
from hydra import compose, initialize_config_dir
from torch import nn

from oasis_dl.cli import CONFIG_PATH
from oasis_dl.cli._common import (
    build_model,
    fit_b2_patch_selection,
    make_loader,
    partitioned_sequences,
)
from oasis_dl.models.sota_3dsctf import ThreeDSCTF
from oasis_dl.training.losses import CombinedObjective
from oasis_dl.training.seed import seed_everything
from oasis_dl.types import Partition

SETTINGS = ((True, 65536.0), (True, 1024.0), (True, 1.0), (False, 1.0))


def _grad_peak(name: str, peaks: dict[str, float]) -> Callable[..., None]:
    def hook(_module: nn.Module, _grad_input: Any, grad_output: Any) -> None:
        if grad_output and isinstance(grad_output[0], torch.Tensor):
            grad = grad_output[0].detach().float()
            value = grad.abs().max().item() if torch.isfinite(grad).all() else math.inf
            peaks[name] = max(peaks.get(name, 0.0), value)

    return hook


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--no-deterministic", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA: mixed precision is a CUDA feature")

    with initialize_config_dir(config_dir=CONFIG_PATH, version_base=None):
        cfg = compose(config_name="config", overrides=["experiment=sota_3dsctf"])
    seed_everything(args.seed, deterministic=not args.no_deterministic)
    train_all = partitioned_sequences(cfg)[Partition.TRAIN]

    model, collate = build_model(cfg)
    if not isinstance(model, ThreeDSCTF):
        raise SystemExit("experiment=sota_3dsctf did not build B2")
    fit_b2_patch_selection(model, train_all)
    device = torch.device("cuda")
    model.to(device).train()

    sample = random.Random(0).sample(train_all, 4)
    batch = next(iter(make_loader(sample, collate=collate, batch_size=4, training=False)))
    batch = batch.to(device)
    objective = CombinedObjective(anatomy_weight=0.0, pos_weight=None)

    peaks: dict[str, float] = {}
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False
    for name, module in model.named_modules():
        is_leaf = not list(module.children())
        if name.startswith("patch_cnns.") and is_leaf and not isinstance(module, nn.ReLU):
            module.register_full_backward_hook(_grad_peak(name, peaks))

    n_params = sum(1 for _ in model.parameters())
    for amp, scale in SETTINGS:
        model.zero_grad(set_to_none=True)
        peaks.clear()
        with torch.autocast("cuda", enabled=amp):
            logits = model(batch)["logits"]
            loss = objective(logits, batch.labels, None, None, anatomy_mask=None)["total"]
        (loss.float() * scale).backward()
        bad = [
            n
            for n, p in model.named_parameters()
            if p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        print(
            f"\n{'mixed precision' if amp else 'fp32'}, loss scale {scale:g}: loss {loss.item():.4f}"
        )
        print(f"  parameters with non-finite gradients: {len(bad)} of {n_params}")
        layers = ", ".join(f"{k.removeprefix('patch_cnns.')}={v:.3g}" for k, v in peaks.items())
        print(f"  largest grad_output per per-patch CNN layer (scaled): {layers}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
