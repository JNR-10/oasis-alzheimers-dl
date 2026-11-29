"""Local, validated stage checkpoints for interrupted preprocessing."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from oasis_dl.utils.files import atomic_copy, file_hash


def checkpointing_enabled() -> bool:
    value = os.environ.get("OASIS_PREPROCESS_CHECKPOINTS", "1")
    if value not in {"0", "1"}:
        raise ValueError("OASIS_PREPROCESS_CHECKPOINTS must be 0 or 1")
    return value == "1"


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class StageCheckpoints:
    """Keep completed stages in one private directory, refusing incompatible reuse."""

    def __init__(self, directory: Path, context: dict[str, object]) -> None:
        self.directory = directory
        self.context = context

    def load(
        self, stage: str, input_path: Path, reference_paths: tuple[Path, Path] | None = None
    ) -> Path | None:
        metadata_path = self.directory / f"{stage}.json"
        if not metadata_path.is_file():
            return None
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        output = self.directory / f"{stage}.nii.gz"
        if (
            metadata["context"] != self.context
            or metadata["input_hash"] != file_hash(input_path)
            or not output.is_file()
            or metadata["output_hash"] != file_hash(output)
        ):
            raise RuntimeError(f"incompatible or damaged preprocessing checkpoint: {metadata_path}")
        references = metadata["references"]
        if bool(reference_paths) != bool(references):
            raise RuntimeError(f"checkpoint reference mismatch: {metadata_path}")
        if reference_paths:
            for index, destination in enumerate(reference_paths):
                snapshot = self.directory / f"{stage}_reference_{index}"
                if not snapshot.is_file() or file_hash(snapshot) != references[index]:
                    raise RuntimeError(f"damaged reference checkpoint: {metadata_path}")
                # Only the visit that makes the subject reference saves reference
                # snapshots, and on a fresh run its register stage writes the reference.
                # Restoring the snapshot does the same, including over a reference an
                # earlier visit left before failing at a later stage.
                if not destination.is_file() or file_hash(destination) != references[index]:
                    atomic_copy(snapshot, destination)
        return output

    def save(
        self,
        stage: str,
        input_path: Path,
        output_path: Path,
        reference_paths: tuple[Path, Path] | None = None,
    ) -> Path:
        output = self.directory / f"{stage}.nii.gz"
        atomic_copy(output_path, output)
        references = []
        if reference_paths:
            for index, source in enumerate(reference_paths):
                snapshot = self.directory / f"{stage}_reference_{index}"
                atomic_copy(source, snapshot)
                references.append(file_hash(snapshot))
        _atomic_json(
            self.directory / f"{stage}.json",
            {
                "context": self.context,
                "input_hash": file_hash(input_path),
                "output_hash": file_hash(output),
                "references": references,
            },
        )
        return output
