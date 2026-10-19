"""Checks of the Eq. (8) split. Run: python tests/test_splits.py (or pytest)."""
import math
import os
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from splits import CAL, FIT, TEST, PooledDataset, draw_cal, make_split  # noqa: E402

SIZES = [1880, 2700, 6300, 10000]


def test_sizes_follow_half_rule():
    s = make_split(SIZES, seed=0)
    task, role = s["task"], s["role"]
    assert (role == FIT).sum() == sum(SIZES) // 10
    for k, N_k in enumerate(SIZES):
        left = N_k - ((role == FIT) & (task == k)).sum()
        assert ((role == CAL) & (task == k)).sum() == left // 2
        assert ((role == TEST) & (task == k)).sum() == left - left // 2


def test_sizes_follow_eq8():
    s = make_split(SIZES, seed=0, rule="eq8")
    task, role = s["task"], s["role"]
    N = sum(SIZES)
    assert len(task) == N and (role == FIT).sum() == N // 10
    rest = N - N // 10
    for k, N_k in enumerate(SIZES):
        U_k = ((role == FIT) & (task == k)).sum()
        assert ((role == CAL) & (task == k)).sum() == math.floor((rest // 2) * Fraction(int(N_k - U_k), rest))
        assert (task == k).sum() == N_k
    assert (role == TEST).sum() == N - (role == CAL).sum() - (role == FIT).sum()


def test_pool_is_covered_once():
    s = make_split(SIZES, seed=1)
    pairs = set(zip(s["task"].tolist(), s["local"].tolist()))
    assert len(pairs) == sum(SIZES)
    assert pairs == {(k, i) for k, n in enumerate(SIZES) for i in range(n)}


def test_deterministic_and_seed_dependent():
    a, b, c = make_split(SIZES, seed=3), make_split(SIZES, seed=3), make_split(SIZES, seed=4)
    assert (a["role"] == b["role"]).all() and (a["role"] != c["role"]).any()


def test_limit_per_task():
    s = make_split(SIZES, seed=0, limit_per_task=500)
    assert all((s["task"] == k).sum() == 500 for k in range(len(SIZES)))
    assert all(len(set(s["local"][s["task"] == k])) == 500 for k in range(len(SIZES)))


def test_redraw_keeps_fit_and_sizes():
    s = make_split(SIZES, seed=0)
    role = draw_cal(s["task"], s["role"], len(SIZES), np.random.default_rng(9))  # same (default) rule
    assert ((role == FIT) == (s["role"] == FIT)).all() and (role != s["role"]).any()
    for k in range(len(SIZES)):
        assert ((role == CAL) & (s["task"] == k)).sum() == ((s["role"] == CAL) & (s["task"] == k)).sum()


def test_pooled_dataset():
    datasets = [[(f"a{i}", i % 3) for i in range(5)], [(f"b{i}", i % 2) for i in range(4)]]
    ds = PooledDataset(datasets, [0, 1, 1], [4, 0, 3])
    assert len(ds) == 3 and [ds[i] for i in range(3)] == [("a4", 0, 1), ("b0", 1, 0), ("b3", 1, 1)]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
