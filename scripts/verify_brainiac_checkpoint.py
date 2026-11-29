"""Verify every BrainIAC backbone tensor is exactly equal to the checkpoint file.

``VisitEncoder._load_pretrained`` (src/oasis_dl/models/encoder.py) calls
``load_state_dict(strict=False)`` and inspects ``missing_keys``/``unexpected_keys``.
That proves every name and shape agrees; it does not compare a single value, so a
checkpoint loader could in principle overwrite with a byte-flipped or truncated copy
and this check would still say "all weights loaded". Run this script for the
value-level guarantee: every backbone tensor must be ``torch.equal`` to its source
after the same ``backbone.`` -> ``vit.`` mapping the encoder uses.

Usage:
    BRAINIAC_CHECKPOINT=/path/to/BrainIAC.ckpt python scripts/verify_brainiac_checkpoint.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

from oasis_dl.models.encoder import VisitEncoder

CHECKPOINT_NAME = "brainiac_vit_b"


def _unwrap_state_dict(raw: object) -> dict[str, torch.Tensor]:
    state = raw
    for key in ("state_dict", "model", "model_state_dict"):
        if isinstance(state, dict) and key in state:
            state = state[key]
            break
    if not isinstance(state, dict):
        raise ValueError(f"checkpoint did not contain a state dict, got {type(raw)}")
    return state


def main() -> int:
    checkpoint_env = os.environ.get("BRAINIAC_CHECKPOINT")
    if not checkpoint_env:
        print(
            "BRAINIAC_CHECKPOINT is not set. Download the official checkpoint from "
            "https://github.com/AIM-KannLab/BrainIAC (research-only licence) and set "
            "BRAINIAC_CHECKPOINT to its local path in .env — nothing here fetches it "
            "automatically.",
            file=sys.stderr,
        )
        return 1
    checkpoint_path = Path(checkpoint_env)
    if not checkpoint_path.exists():
        print(f"no file at {checkpoint_path} (from BRAINIAC_CHECKPOINT)", file=sys.stderr)
        return 1

    spec = VisitEncoder.checkpoint_provenance(CHECKPOINT_NAME)

    # Raises if any name or shape disagrees (encoder.py's own check).
    encoder = VisitEncoder(
        backbone=spec.backbone,
        embedding_dim=768,
        volume_shape=(96, 96, 96),
        pretrained=CHECKPOINT_NAME,
        checkpoint_path=checkpoint_path,
    )

    state = _unwrap_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    prefix = spec.key_prefix
    source = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}

    network = encoder.body.vit if hasattr(encoder.body, "vit") else encoder.body
    network_state = network.state_dict()

    mismatched: list[tuple[str, str]] = []
    for name, tensor in network_state.items():
        source_tensor = source.get(name)
        if source_tensor is None:
            mismatched.append((name, "missing from checkpoint"))
            continue
        if not torch.equal(tensor, source_tensor.to(dtype=tensor.dtype)):
            mismatched.append((name, "value differs from checkpoint"))

    total = len(network_state)
    matched = total - len(mismatched)
    print(f"{matched} of {total} backbone tensors exactly equal the checkpoint")
    for name, reason in mismatched[:10]:
        print(f"  mismatch: {name} ({reason})")
    if len(mismatched) > 10:
        print(f"  ... and {len(mismatched) - 10} more")
    return 0 if not mismatched else 1


if __name__ == "__main__":
    raise SystemExit(main())
