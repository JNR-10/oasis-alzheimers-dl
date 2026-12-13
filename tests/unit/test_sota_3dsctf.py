"""Arm B2 (3DSC-TF): the network, and the patch selection that is fitted on labels.

The selection is the one place B2 touches a control (ADR-0001): it reads labels, so it
must see training subjects only, and evaluation must restore it rather than refit it.
"""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tests.helpers import make_sequence

from oasis_dl.models.sota_3dsctf import (
    ThreeDSCTF,
    fit_patch_selection,
    patch_grid_shape,
    select_patches,
)
from oasis_dl.types import Label

SHAPE = (16, 16, 16)
PATCH, STRIDE, N = 8, 4, 4  # a 3 x 3 x 3 candidate grid


def _model(**overrides: object) -> ThreeDSCTF:
    kwargs: dict[str, object] = {
        "volume_shape": SHAPE,
        "patch_size": PATCH,
        "patch_stride": STRIDE,
        "n_patches": N,
        "embedding_dim": 8,
        "n_transformer_layers": 1,
        "n_heads": 2,
        "mlp_ratio": 2.0,
    }
    kwargs.update(overrides)
    return ThreeDSCTF(**kwargs)  # type: ignore[arg-type]


ORIGINS = torch.tensor([[0, 0, 0], [4, 4, 4], [8, 0, 4], [0, 8, 8]])


def _fitted() -> ThreeDSCTF:
    model = _model()
    model.set_patch_origins(ORIGINS)
    return model.eval()


def _batch(scans: torch.Tensor) -> SimpleNamespace:
    """Only ``scans`` is read by B2's forward pass."""
    return SimpleNamespace(scans=scans)


class TestTheNetwork:
    def test_returns_one_logit_per_sequence(self) -> None:
        out = _fitted()(_batch(torch.randn(3, 1, 1, *SHAPE)))
        assert set(out) == {"logits"}
        assert out["logits"].shape == (3,)

    def test_reads_only_the_target_visit(self) -> None:
        model = _fitted()
        scans = torch.randn(2, 2, 1, *SHAPE)
        changed = scans.clone()
        changed[:, 0] += 10.0  # the earlier visit
        with torch.no_grad():
            assert torch.equal(model(_batch(scans))["logits"], model(_batch(changed))["logits"])

    def test_refuses_to_run_before_its_patches_are_fitted(self) -> None:
        with pytest.raises(RuntimeError, match="not fitted"):
            _model()(_batch(torch.randn(1, 1, 1, *SHAPE)))

    def test_refuses_a_volume_of_another_shape(self) -> None:
        with pytest.raises(ValueError, match="volumes"):
            _fitted()(_batch(torch.randn(1, 1, 1, 16, 16, 12)))

    def test_extracts_the_selected_patches_in_selection_order(self) -> None:
        volumes = torch.randn(2, 1, *SHAPE)
        patches = _fitted().extract_patches(volumes)
        assert patches.shape == (2, N, PATCH, PATCH, PATCH)
        for i, (d, h, w) in enumerate(ORIGINS.tolist()):
            expected = volumes[:, 0, d : d + PATCH, h : h + PATCH, w : w + PATCH]
            assert torch.equal(patches[:, i], expected)

    def test_each_patch_has_its_own_cnn(self) -> None:
        """Packing the per-patch CNNs into grouped convolutions must not share anything
        between patches: changing one patch changes only that patch's token."""
        cnns = _fitted().patch_cnns
        patches = torch.randn(2, N, PATCH, PATCH, PATCH)
        changed = patches.clone()
        changed[:, 2] += 1.0
        with torch.no_grad():
            delta = (cnns(changed) - cnns(patches)).abs().amax(dim=(0, 2))
        assert delta[2] > 0
        assert torch.all(delta[torch.arange(N) != 2] == 0)


class TestPatchOrigins:
    def test_a_checkpoint_carries_the_fitted_selection(self) -> None:
        model = _fitted()
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)

        restored = _model()
        assert not restored.is_fitted
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        restored.eval()
        assert torch.equal(restored.patch_origins, ORIGINS)
        scans = torch.randn(2, 1, 1, *SHAPE)
        with torch.no_grad():
            assert torch.equal(model(_batch(scans))["logits"], restored(_batch(scans))["logits"])

    @pytest.mark.parametrize(
        ("origins", "message"),
        [
            (torch.tensor([[1, 0, 0], [4, 4, 4], [8, 0, 4], [0, 8, 8]]), "grid"),
            (torch.tensor([[12, 0, 0], [4, 4, 4], [8, 0, 4], [0, 8, 8]]), "outside"),
            (torch.tensor([[0, 0, 0], [0, 0, 0], [8, 0, 4], [0, 8, 8]]), "repeat"),
            (torch.tensor([[0, 0, 0]]), "expected"),
        ],
    )
    def test_rejects_origins_that_are_not_a_valid_selection(
        self, origins: torch.Tensor, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            _model().set_patch_origins(origins)

    def test_rejects_a_geometry_that_does_not_tile_the_volume(self) -> None:
        with pytest.raises(ValueError, match="tile"):
            patch_grid_shape((16, 16, 15), PATCH, STRIDE)


def _planted_cohort(n_per_class: int = 12, seed: int = 0) -> tuple[np.ndarray, list[int]]:
    """Patch sums for noise volumes where impaired scans are brighter in one patch."""
    rng = np.random.default_rng(seed)
    labels = [1] * n_per_class + [0] * n_per_class
    sums = rng.normal(0.0, 1.0, size=(len(labels), 3, 3, 3))
    sums[:n_per_class, 2, 1, 0] += 3.0  # grid (2, 1, 0) = voxel origin (8, 4, 0)
    return sums, labels


class TestPatchSelection:
    def test_picks_the_planted_discriminative_patch_first(self) -> None:
        sums, labels = _planted_cohort()
        origins = select_patches(sums, labels, n_patches=N, stride=STRIDE)
        assert origins.shape == (N, 3)
        assert origins[0].tolist() == [8, 4, 0]

    def test_is_deterministic(self) -> None:
        sums, labels = _planted_cohort()
        first = select_patches(sums, labels, n_patches=N, stride=STRIDE)
        assert torch.equal(first, select_patches(sums, labels, n_patches=N, stride=STRIDE))

    def test_a_constant_patch_ranks_last_rather_than_first(self) -> None:
        sums, labels = _planted_cohort()
        sums[:, 0, 0, 0] = 5.0  # t-test undefined: NaN p-value
        origins = select_patches(sums, labels, n_patches=27, stride=STRIDE)
        assert origins[-1].tolist() == [0, 0, 0]

    def test_needs_both_classes(self) -> None:
        sums, _ = _planted_cohort()
        with pytest.raises(ValueError, match="both classes"):
            select_patches(sums, [1] * len(sums), n_patches=N, stride=STRIDE)

    def test_reads_only_the_target_visits_of_the_sequences_it_is_given(self) -> None:
        """The caller hands in the training partition; fitting must read those target
        scans and nothing else: no context visits, no other subjects."""
        sequences = [
            make_sequence(f"TR{i}", label=Label.IMPAIRED if i % 2 else Label.COGNITIVELY_NORMAL)
            for i in range(6)
        ]
        held_out = make_sequence("VAL0", label=Label.IMPAIRED)
        read: list[Path] = []

        def spy(path: Path) -> torch.Tensor:
            read.append(path)
            return torch.randn(1, *SHAPE)

        fit_patch_selection(sequences, patch_size=PATCH, stride=STRIDE, n_patches=N, load=spy)
        assert read == [s.target_visit.scan_path for s in sequences]
        assert held_out.target_visit.scan_path not in read
