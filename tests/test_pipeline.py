"""Conformal stage end to end on a synthetic cache. Run: python tests/test_pipeline.py (or pytest)."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from conformal import eps_lower_bound  # noqa: E402
from main_conformal import run  # noqa: E402
from splits import CAL, TEST, draw_cal  # noqa: E402

SIZES, ALPHA = [5, 3, 4], 0.1


def synthetic_cache(n=6000, seed=0):
    """What main_forward.py would write: a decent gate and heads that are right ~80% of the time."""
    rng = np.random.default_rng(seed)
    K, offsets = len(SIZES), np.concatenate([[0], np.cumsum(SIZES)])
    task = rng.integers(K, size=n)
    label = rng.integers(np.array(SIZES)[task])
    p = 0.85 * np.eye(K)[task] + 0.15 * rng.dirichlet(np.ones(K) * 0.3, size=n)
    q = np.concatenate([rng.dirichlet(np.ones(s), size=n) for s in SIZES], axis=1)
    for i in range(n):  # sharpen the own-task head around the true label
        blk = slice(offsets[task[i]], offsets[task[i] + 1])
        q[i, blk] *= 0.3
        q[i, offsets[task[i]] + label[i]] += 0.7
    role = draw_cal(task, np.full(n, TEST), K, rng)
    return dict(task=task, label=label, role=role, p=p.astype(np.float32), q=q.astype(np.float32),
                offsets=offsets, tasks=np.array(["A", "B", "C"]))


def test_run_covers_every_task():
    cache = synthetic_cache()
    n_cal = [int(((cache["role"] == CAL) & (cache["task"] == k)).sum()) for k in range(len(SIZES))]
    eps = eps_lower_bound(len(SIZES), ALPHA, min(n_cal))
    df = run(cache, ALPHA, taus=[1, 10], eps=eps, reps=3, seed=0)
    assert len(df) == 3 * 3 * (len(SIZES) + 1)  # methods x reps x (tasks + all)
    mean = df.groupby(["method", "tau", "task"])[["coverage", "size", "inf_own"]].mean()
    print(mean.round(3).to_string())
    assert (mean["coverage"] > 1 - ALPHA - 0.03).all()
    tau1 = df[(df.method == "adaptive") & (df.tau == 1)]
    assert (tau1["inf_own"] == 0).all()                      # Proposition 1
    assert (df[df.task == "all"]["size"] < sum(SIZES)).all()  # sets are not trivial
    rep0 = df[(df.rep == 0) & (df.task == "all")]
    assert (rep0["n_test"] == (cache["role"] == TEST).sum()).all()


def test_run_several_alphas():
    cache = synthetic_cache(3000)
    alphas = [0.05, 0.2, 0.5]
    df = run(cache, alphas, taus=[2], eps=0.3, seed=1, uniform=False)
    assert len(df) == len(alphas) * (len(SIZES) + 1)
    assert sorted(df["alpha"].unique()) == alphas
    for col in ["task_cov", "label_given_task", "inf_q", "inf_q_task", "all_finite", "size_finite", "min_n_cal",
                "n_L0", "n_L1", "n_L2", "cov_L0", "cov_L1", "cov_L2"]:
        assert col in df.columns
    assert "n_L3" not in df.columns                         # bins r = 0..tau only
    assert (df[["n_L0", "n_L1", "n_L2"]].sum(1) == df["n_test"]).all()  # the bins J_{k,r} partition each task
    pooled = df[df.task == "all"].set_index("alpha")
    assert (pooled["size"].diff().dropna() <= 0).all()      # same L for every alpha: sets shrink with alpha
    assert (pooled["coverage"] <= pooled["task_cov"] + 1e-12).all()
    assert np.allclose(pooled["label_given_task"], pooled["coverage"] / pooled["task_cov"])
    single = run(cache, 0.2, taus=[2], eps=0.3, seed=1, uniform=False)
    pd.testing.assert_frame_equal(single.drop(columns="alpha").reset_index(drop=True),
                                  df[df.alpha == 0.2].drop(columns="alpha").reset_index(drop=True))


def test_cli():
    cache = synthetic_cache(2000)
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "r"))
        np.savez(os.path.join(d, "r", "cache.npz"), **cache)
        with open(os.path.join(d, "r", "config.json"), "w") as f:
            json.dump(dict(alpha=ALPHA, eps=0.2), f)
        subprocess.run([sys.executable, os.path.join(ROOT, "src", "main_conformal.py"), "--out-root", d,
                        "--run", "r", "--tau", "1", "5", "--reps", "2"], check=True, capture_output=True)
        df = pd.read_csv(os.path.join(d, "r", "results.csv"))
    assert set(df["task"]) == {"A", "B", "C", "all"} and set(df["method"]) == {"adaptive", "uniform"}
    assert len(df) == 3 * 2 * 4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
