"""Pilot report on fake per-seed runs. Run: python tests/test_report.py (or pytest)."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from report import accuracy_table, bin_sizes, load, mean_sd, per_seed  # noqa: E402

TASKS, ALPHAS = ["A", "B", "C"], [0.1, 0.2]


def fake_run(d, run, seed, rng):
    """results.csv rows as main_conformal.py writes them (adaptive, tau 2, rep 0) and config.json."""
    os.makedirs(os.path.join(d, run))
    rows = []
    for alpha in ALPHAS:
        for task in TASKS + ["all"]:
            cov = rng.uniform(0.5, 1)
            rows.append(dict(method="adaptive", tau=2, eps=0.3, alpha=alpha, rep=0, task=task, coverage=cov,
                             task_cov=1.0, label_given_task=cov, size=3.0, tasks_in_set=1.5, inf_q=0.1,
                             inf_any=0.2, all_finite=0.8, size_finite=2.5, tasks_in_set_finite=1.2,
                             inf_q_task=0.1 if task != "all" else np.nan, inf_own=0.0,
                             mow_acc={"A": 0.9, "B": 0.8, "C": 0.7, "all": 0.8}[task] + 0.01 * seed,
                             n_L0=0 if task == "C" else 5, n_L1=10, n_L2=30,  # task C: empty bin r = 0
                             cov_L0=np.nan if task == "C" else rng.uniform(0.3, 1),
                             cov_L1=rng.uniform(0.3, 1), cov_L2=rng.uniform(0.3, 1)))
    rows.append(dict(rows[0], method="uniform", tau=0))  # must be filtered out
    pd.DataFrame(rows).to_csv(os.path.join(d, run, "results.csv"), index=False)
    sizes = dict(fit=[10, 11, 12], cal=[45, 50, 55], test=[45, 50, 56])
    with open(os.path.join(d, run, "config.json"), "w") as f:
        json.dump(dict(tasks=TASKS, seed=seed, sizes=sizes), f)


def test_report_tables_and_plots():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        runs = ["s0", "s1"]
        for seed, run in enumerate(runs):
            fake_run(d, run, seed, rng)
        df, sizes, tasks = load(d, runs, "adaptive", 2)
        assert tasks == TASKS and set(df.method) == {"adaptive"} and len(sizes) == 2 * len(TASKS)
        assert (sizes["N_k"] == sizes["U_k"] + sizes["n_k"] + sizes["T_k"]).all()

        seeds = per_seed(df, tasks)
        for (run, alpha), row in seeds.iterrows():  # FSC is the minimum over tasks within one seed
            ck = df[(df.run == run) & (df.alpha == alpha) & df.task.isin(TASKS)]["coverage"]
            assert np.isclose(row["FSC"], ck.min())
        agg = mean_sd(seeds, "alpha")
        assert np.allclose(agg["FSC_mean"], seeds["FSC"].groupby("alpha").mean())
        for (run, alpha), row in seeds.iterrows():  # FSC_all: min over tasks and non-empty bins, within a seed
            ckr = df[(df.run == run) & (df.alpha == alpha) & df.task.isin(TASKS)][["cov_L0", "cov_L1", "cov_L2"]]
            assert np.isclose(row["FSC_all"], np.nanmin(ckr.to_numpy()))
            assert np.isnan(row["c_C_r0"])  # the empty bin is skipped, not counted as 0
        assert np.allclose(agg["FSC_all_mean"], seeds["FSC_all"].groupby("alpha").mean())
        nb = bin_sizes(df, tasks)
        assert nb.loc["C", ("mean", "r0")] == 0 and nb.loc["A", ("min", "r2")] == 30

        acc = accuracy_table(df, tasks)
        assert list(acc.columns) == TASKS + ["Avg Acc"]
        assert np.isclose(acc.loc["s0", "Avg Acc"], 0.8) and np.isclose(acc.loc["mean", "Avg Acc"], 0.805)

        out = os.path.join(d, "report")
        subprocess.run([sys.executable, os.path.join(ROOT, "src", "report.py"), "--out-root", d,
                        "--runs", *runs, "--tau", "2", "--out", out], check=True, capture_output=True)
        for name in ["split_sizes.csv", "accuracy.csv", "accuracy.md", "coverage.csv", "efficiency.csv",
                     "inf_quantiles.csv", "coverage_tuple.png", "coverage_task.png",
                     "coverage_label_given_task.png", "fsc.png", "fsc_all.png", "fsc_compare.png", "fsc_all_bins.csv"]:
            assert os.path.isfile(os.path.join(out, name)), name


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
