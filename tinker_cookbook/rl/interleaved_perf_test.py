"""Bit-for-bit schedule equivalence tests for _InterleavedRLDataset."""

from __future__ import annotations

import itertools
import random

import pytest

from tinker_cookbook.rl.dataset_utils import cycle_permutation
from tinker_cookbook.rl.interleaved import _InterleavedRLDataset
from tinker_cookbook.rl.interleaved_test import (
    MockRLDataset,
    RaggedDataset,
    RaggedLastBatchDataset,
)
from tinker_cookbook.rl.types import RLDataset


def _reference_schedule(
    source_total_groups: list[int],
    weights: list[float],
    groups_per_batch: int,
    total_batches: int,
    seed: int,
) -> list[list[tuple[int, int]]]:
    total_weight = sum(weights)
    norm_weights = [w / total_weight for w in weights]
    rng = random.Random(seed)
    n_sources = len(source_total_groups)
    cycles = [0] * n_sources
    permutations = [
        cycle_permutation(source_total_groups[i], f"{seed}:{i}", 0) for i in range(n_sources)
    ]
    positions = [0] * n_sources
    schedule: list[list[tuple[int, int]]] = []
    for _ in range(total_batches):
        batch: list[tuple[int, int]] = []
        for _ in range(groups_per_batch):
            src_idx = rng.choices(range(n_sources), weights=norm_weights, k=1)[0]
            if positions[src_idx] >= source_total_groups[src_idx]:
                cycles[src_idx] += 1
                permutations[src_idx] = cycle_permutation(
                    source_total_groups[src_idx], f"{seed}:{src_idx}", cycles[src_idx]
                )
                positions[src_idx] = 0
            flat_idx = permutations[src_idx][positions[src_idx]]
            batch.append((src_idx, flat_idx))
            positions[src_idx] += 1
        schedule.append(batch)
    return schedule


@pytest.mark.parametrize(
    "source_specs,weights,gpb,total_batches,seed",
    [
        # Single source with cycling
        ([(7, 3)], [1.0], 5, 25, 42),
        # Two sources with uneven weights and multiple cycles
        ([(13, 4), (9, 2)], [0.75, 0.25], 16, 40, 123),
        # Four ragged sources with diverse weights
        ([(15, 8), (20, 4), (7, 3), (12, 6)], [0.1, 0.45, 0.25, 0.2], 24, 60, 99),
    ],
)
def test_schedule_matches_rng_choices_bit_for_bit(
    source_specs: list[tuple[int, int]],
    weights: list[float],
    gpb: int,
    total_batches: int,
    seed: int,
) -> None:
    sources: list[RLDataset] = [
        RaggedLastBatchDataset(f"s{i}", nb, sg, max(1, sg // 2))
        if i % 2 == 1
        else MockRLDataset(f"s{i}", nb, sg)
        for i, (nb, sg) in enumerate(source_specs)
    ]
    ds = _InterleavedRLDataset(
        sources=sources,
        weights=weights,
        groups_per_batch=gpb,
        total_batches=total_batches,
        seed=seed,
    )
    expected = _reference_schedule(ds._source_total_groups, weights, gpb, total_batches, seed)
    assert ds._schedule == expected

    for batch_idx in range(total_batches):
        got = ds.get_batch(batch_idx)
        got_ids = [(b.logging_tags()[0], b.idx) for b in got]  # type: ignore[attr-defined]
        expected_ids = []
        for src_idx, flat_idx in expected[batch_idx]:
            sg = source_specs[src_idx][1]
            sb = sources[src_idx].get_batch(flat_idx // sg)
            b = sb[flat_idx % sg]
            expected_ids.append((b.logging_tags()[0], b.idx))  # type: ignore[attr-defined]
        assert got_ids == expected_ids


def test_ragged_batch_error_preserved_with_packed_schedule() -> None:
    """Packed schedule preserves the descriptive IndexError on non-last ragged batches."""
    src = RaggedDataset()
    ds = _InterleavedRLDataset(
        sources=[src],
        weights=[1.0],
        groups_per_batch=4,
        total_batches=2,
        seed=0,
    )
    with pytest.raises(IndexError, match="same number of groups as batch 0"):
        ds.get_batch(0)


def test_schedule_matches_unnormalized_weights_equivalence() -> None:
    srcs: list[RLDataset] = [
        MockRLDataset(f"d{i}", num_batches=10, groups_per_batch=4) for i in range(3)
    ]
    ds_scaled = _InterleavedRLDataset(
        srcs, [10.0, 20.0, 30.0], groups_per_batch=8, total_batches=15, seed=5
    )
    ds_unit = _InterleavedRLDataset(
        srcs, [1.0, 2.0, 3.0], groups_per_batch=8, total_batches=15, seed=5
    )
    # Use normalized cumulative weights via itertools.accumulate to verify exact agreement
    norm_a = list(itertools.accumulate([w / 60.0 for w in [10.0, 20.0, 30.0]]))
    norm_b = list(itertools.accumulate([w / 6.0 for w in [1.0, 2.0, 3.0]]))
    assert all(abs(a - b) < 1e-15 for a, b in zip(norm_a, norm_b, strict=True))
    assert ds_scaled._schedule == ds_unit._schedule
