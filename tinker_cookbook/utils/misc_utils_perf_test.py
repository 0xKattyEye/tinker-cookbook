"""Equivalence, edge-case, and invariant tests for misc_utils helpers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tinker_cookbook.utils.misc_utils import all_same, dict_mean, split_list


def test_dict_mean_matches_numpy_reference_with_missing_and_none() -> None:
    rng = np.random.default_rng(123)
    keys = [f"k{i}" for i in range(15)]
    batch: list[dict[str, float | int | None]] = []
    for row_idx in range(500):
        row: dict[str, float | int | None] = {}
        for col_idx, key in enumerate(keys):
            code = (row_idx * 31 + col_idx * 17) % 11
            if code == 0:
                continue  # missing key
            if code == 1:
                row[key] = None
            elif code == 2:
                row[key] = int(rng.integers(-100, 100))
            else:
                row[key] = float(rng.normal())
        batch.append(row)

    got = dict_mean(batch)
    ref_vals: dict[str, list[float | int]] = {}
    for row in batch:
        for key, value in row.items():
            if value is not None:
                ref_vals.setdefault(key, []).append(value)
    ref = {k: float(np.mean(vs)) for k, vs in ref_vals.items()}

    assert set(got.keys()) == set(ref.keys())
    for k, expected in ref.items():
        assert isinstance(got[k], float)
        assert math.isclose(got[k], expected, rel_tol=1e-12, abs_tol=1e-12)


def test_dict_mean_special_values() -> None:
    assert dict_mean([]) == {}
    assert dict_mean([{"a": None}, {"b": None}]) == {}
    assert dict_mean([{"x": 1}, {"x": 2}, {"x": 3}]) == {"x": 2.0}
    assert type(dict_mean([{"x": 4}])["x"]) is float

    nan_out = dict_mean([{"x": float("nan")}, {"x": 1.0}])
    assert math.isnan(nan_out["x"])

    inf_out = dict_mean([{"x": float("inf")}, {"x": 1.0}])
    assert math.isinf(inf_out["x"]) and inf_out["x"] > 0


def test_all_same_cases() -> None:
    assert all_same([]) is True
    assert all_same([7]) is True
    assert all_same([0.0] * 64) is True
    assert all_same(["a", "a", "a"]) is True
    assert all_same([0.0] * 63 + [1.0]) is False
    assert all_same([1.0] + [0.0] * 63) is False
    assert all_same([float("nan"), float("nan")]) is False


@pytest.mark.parametrize("n,k", [(5, 2), (5, 3), (10, 10), (100, 7), (122, 14), (1000, 16)])
def test_split_list_invariants(n: int, k: int) -> None:
    data = list(range(n))
    parts = split_list(data, k)
    assert len(parts) == k
    assert [x for part in parts for x in part] == data

    sizes = [len(part) for part in parts]
    assert max(sizes) - min(sizes) <= 1
    assert sum(sizes) == n
    # Longer sublists are distributed uniformly via exact integer Bresenham edges
    expected_edges = [(i * n) // k for i in range(k + 1)]
    assert [len(part) for part in parts] == [
        expected_edges[i + 1] - expected_edges[i] for i in range(k)
    ]


def test_split_list_non_list_sequence_and_errors() -> None:
    assert split_list((10, 20, 30, 40, 50), 2) == [[10, 20], [30, 40, 50]]
    assert split_list(range(5), 3) == [[0], [1, 2], [3, 4]]

    with pytest.raises(ValueError, match="positive"):
        split_list([1, 2, 3], 0)
    with pytest.raises(ValueError, match="Cannot split"):
        split_list([1, 2], 3)
    with pytest.raises(ValueError, match="Cannot split"):
        split_list([], 1)
