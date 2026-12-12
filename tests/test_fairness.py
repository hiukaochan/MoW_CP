"""Fairness metric, per-sample scores and the table writer. Run: python tests/test_fairness.py (or pytest)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import evaluate  # noqa: E402
import main_table  # noqa: E402
from fairness import accuracy_entropy, fairness, task_fairness  # noqa: E402


def _scores(task, label, ce, route=None, correct=None):
    task, label = np.array(task), np.array(label)
    return dict(task=task, label=label, route=task if route is None else np.array(route),
                correct=np.ones(len(task), bool) if correct is None else np.array(correct),
                correct_true=np.ones(len(task), bool), ce=np.array(ce, float))


def test_task_fairness_by_hand():
    # task 0: classes 0 and 1; task 1: classes 0, 1, 2
    merged = _scores([0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 0, 1, 2, 2], [1.0, 3.0, 0.5, 2.0, 1.0, 4.0, 2.0])
    ref = _scores([0, 0, 0, 1, 1, 1, 1], [0, 0, 1, 0, 1, 2, 2], [0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0])
    # task 0: E = (2 - 0.5, 0.5 - 0.5) = (1.5, 0) -> 1.5; task 1: E = (1, 0, 2) -> 2
    assert task_fairness(merged, ref, 0) == pytest.approx(1.5)
    assert task_fairness(merged, ref, 1) == pytest.approx(2.0)
    mean, per = fairness(merged, ref, 2)
    assert mean == pytest.approx(1.75) and per == pytest.approx([1.5, 2.0])
    assert fairness(ref, ref, 2)[0] == 0


def test_accuracy_entropy_by_hand():
    assert accuracy_entropy([70.0] * 8) == pytest.approx(1)          # equal accuracies
    assert accuracy_entropy([90.0, 0.0, 0.0]) == pytest.approx(0)    # 0 log 0 = 0
    # pi = (3/4, 1/4): H = (3/4 log 4/3 + 1/4 log 4) / log 2 = 2 - 3/4 log2(3)
    assert accuracy_entropy([75.0, 25.0]) == pytest.approx(2 - 0.75 * np.log2(3))
    assert accuracy_entropy([0.6, 0.2]) == pytest.approx(accuracy_entropy([75.0, 25.0]))  # scale-free
    assert accuracy_entropy([90, 80, 70]) > accuracy_entropy([100, 80, 60])
    for undefined in ([0.0, 0.0], [50.0, np.nan], [50.0]):
        assert np.isnan(accuracy_entropy(undefined))


def test_scores_from_logprobs():
    offsets = np.array([0, 2, 5])  # task 0: 2 classes, task 1: 3 classes
    logp = np.log(np.array([
        [.9, .1, .2, .7, .1],   # task 0, label 0, routed to 0: correct
        [.9, .1, .2, .7, .1],   # task 0, label 0, routed to 1: wrong head
        [.3, .7, .1, .1, .8],   # task 1, label 2, routed to 1: correct
        [.3, .7, .6, .3, .1],   # task 1, label 1, routed to 1: head says 0
    ]))
    s = evaluate.scores_from_logprobs([0, 0, 1, 1], [0, 0, 2, 1], [0, 1, 1, 1], logp, offsets)
    assert s["correct"].tolist() == [True, False, True, False]
    assert s["correct_true"].tolist() == [True, True, True, False]
    assert np.allclose(s["ce"], -np.log([.9, .9, .8, .3]))
    summ = evaluate.summary(s, ["A", "B"])
    assert summ["A"]["acc"] == 50 and summ["B"]["acc"] == 50 and summ["A"]["acc_true"] == 100


def test_table_on_fake_runs(tmp_path):
    tasks = ["A", "B"]
    root = tmp_path / "M"
    rng = np.random.default_rng(0)
    n = 40
    task = np.repeat([0, 1], n // 2)
    label = rng.integers(0, 3, n)
    for seed in (0, 1):
        for method, acc in [("individual", 1.0), ("task_arithmetic", 0.6), ("smile", 0.8), ("free", 0.7)]:
            d = root / method / f"s{seed}"
            d.mkdir(parents=True)
            correct = rng.random(n) < acc
            np.savez(d / "scores.npz", task=task, label=label, route=task, correct=correct, correct_true=correct,
                     ce=rng.random(n) + (1 - acc))
        # a MoW-style cache: K = 2 heads with 3 classes each
        d = root / f"ours_s{seed}"
        d.mkdir(parents=True)
        q = rng.dirichlet(np.ones(3), size=(n, 2)).reshape(n, 6)
        q[np.arange(n), 3 * task + label] += 5
        q /= q.reshape(n, 2, 3).sum(2).repeat(3, axis=1)
        p = np.eye(2)[task] * 0.9 + 0.05
        np.savez(d / "cache.npz", task=task, label=label, role=np.full(n, 2), p=p, q=q, offsets=np.array([0, 3, 6]),
                 tasks=np.array(tasks))
    main_table.main(["--model", "M", "--tasks", "A,B", "--seeds", "0", "1", "--out-root", str(tmp_path),
                     "--static-route", "gate"])
    for f in ["table.csv", "table.md", "table.tex", "table.png", "table_long.csv", "table_true_head.md"]:
        assert (root / f).exists(), f
    md = (root / "table.md").read_text()
    assert "**100.00 ± 0.0**" in md  # Ours is exact on the fake cache: best Avg in bold
    long = __import__("pandas").read_csv(root / "table_long.csv")
    assert set(long.method) == {"individual", "task_arithmetic", "smile", "free", "ours"}
    assert (long[long.method == "individual"].Fairness == 0).all()
    assert np.allclose(long.Entropy, [100 * accuracy_entropy(r) for r in long[["acc_A", "acc_B"]].to_numpy()])
    assert "| H_fair (%) ↑ |" in md
    ours = [r for r in md.splitlines() if r.startswith("| Ours")][0].split(" | ")
    assert ours[-2] == "**100.00 ± 0.0**"  # equal accuracies
    tex = [r for r in (root / "table.tex").read_text().splitlines() if "textbf{Ours}" in r]
    assert tex[0].count("&") == len(tasks) + 3


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_ranks_share_ties():
    import pandas as pd
    mean = pd.DataFrame({'Avg': [70.001, 70.0, 60.0, 50.0], 'Fairness': [1.0, 2.0, 2.0, np.nan]},
                        index=['a', 'b', 'c', 'd'])
    best = main_table.ranks(mean, ['Avg', 'Fairness'], lower_better=('Fairness',))
    assert best['Avg'] == ({'a', 'b'}, {'c'})
    assert best['Fairness'] == ({'a'}, {'b', 'c'})


def test_cell_decimals():
    import pandas as pd
    mean, sd = pd.DataFrame({'Avg': [88.711]}, index=['a']), pd.DataFrame({'Avg': [0.313]}, index=['a'])
    none = {'Avg': (set(), set())}
    assert main_table.cell(mean, sd, 'a', 'Avg', none, 'md') == '88.71 ± 0.3'  # mean: 2 decimals, sd: 1
    assert main_table.cell(mean, sd, 'a', 'Avg', none, 'tex') == r'88.71{\scriptsize$\pm$0.3}'
    one_seed = sd * np.nan
    assert main_table.cell(mean, one_seed, 'a', 'Avg', none, 'md') == '88.71'  # one seed: no sd
    assert main_table.cell(mean, one_seed, 'a', 'Avg', none, 'tex') == '88.71'
    assert main_table.cell(mean, sd, 'missing', 'Avg', none, 'tex') == ''      # no result: blank
