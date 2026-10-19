"""Checks of the conformal step against the spec. Run: python tests/test_conformal.py (or pytest)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from conformal import (TaskwiseAdaptiveCP, eps_lower_bound, smooth_gate, split_quantile,  # noqa: E402
                       weighted_quantile)


def noisy_gate(task, K, sharp, rng):
    """Gate that puts weight `sharp` on the true task and spreads the rest at random."""
    return sharp * np.eye(K)[task] + (1 - sharp) * rng.dirichlet(np.ones(K) * 0.5, size=len(task))


def algorithm_c_literal(p_eps_test, L, p_eps_cal, s_cal, alpha):
    """Alg. C lines 5-14 for one test point and one task, written as in the spec."""
    l_star = sum(L[a] * np.log(p_eps_test[a]) for a in range(len(L)))
    l_cal = [sum(L[a] * np.log(g[a]) for a in range(len(L))) for g in p_eps_cal]
    z = np.logaddexp.reduce([l_star] + l_cal)
    w_star, w = np.exp(l_star - z), [np.exp(l - z) for l in l_cal]
    for t in sorted(set(s_cal)):                       # inf{t : F((-inf, t]) >= 1 - alpha}
        if sum(wi for wi, si in zip(w, s_cal) if si <= t) >= 1 - alpha - 1e-12:
            return t, w_star
    return np.inf, w_star


def test_weighted_quantile_uniform_matches_split():
    rng = np.random.default_rng(0)
    for n in [9, 50, 199]:
        s = np.sort(rng.standard_normal(n))
        for alpha in [0.05, 0.1, 0.3]:
            Q, _ = weighted_quantile(s, np.zeros((1, n)), np.zeros(1), alpha)
            assert Q[0] == split_quantile(s, alpha)


def test_weighted_quantile_infinite():
    s = np.arange(5.0)
    # test weight carries > alpha of the mass -> unreachable -> +inf
    Q, w = weighted_quantile(s, np.zeros((1, 5)), np.log([10.0]), 0.1)
    assert np.isinf(Q[0]) and np.isclose(w[0], 10 / 15)


def test_several_alphas_share_one_draw():
    rng = np.random.default_rng(5)
    K, n, m, tau, eps = 3, 300, 40, 2, 0.3
    task = rng.integers(K, size=n)
    p_cal, q_true = noisy_gate(task, K, 0.7, rng), rng.uniform(size=n)
    p_test = noisy_gate(rng.integers(K, size=m), K, 0.7, rng)
    alphas = [0.05, 0.1, 0.3, 0.5]
    Q, L, w = TaskwiseAdaptiveCP(K, 0.1, tau, eps, seed=3).calibrate(p_cal, q_true, task).quantiles(p_test, alphas)
    assert Q.shape == (len(alphas), m, K)
    assert (Q[1:] <= Q[:-1]).all()          # higher alpha, lower (or equal, or both +inf) quantile
    for i, alpha in enumerate(alphas):      # same seed -> same L -> same Q as a single-alpha run
        Q1, L1, w1 = TaskwiseAdaptiveCP(K, alpha, tau, eps, seed=3).calibrate(p_cal, q_true, task).quantiles(p_test)
        assert (L1 == L).all() and np.allclose(w1, w) and np.array_equal(Q1, Q[i])


def test_matches_literal_algorithm_c():
    rng = np.random.default_rng(1)
    K, n, m, alpha = 4, 60, 25, 0.1
    for tau, eps in [(1, 0.3), (7, 0.05), (40, 1.0)]:
        task = rng.integers(K, size=n)
        p_cal, q_true = noisy_gate(task, K, 0.6, rng), rng.uniform(size=n)
        p_test = noisy_gate(rng.integers(K, size=m), K, 0.6, rng)
        cp = TaskwiseAdaptiveCP(K, alpha, tau, eps, seed=0).calibrate(p_cal, q_true, task)
        Q, L, w = cp.quantiles(p_test)
        assert (L.sum(1) == tau).all()
        for j in range(m):
            for k in range(K):
                idx = np.flatnonzero(task == k)
                Q_ref, w_ref = algorithm_c_literal(
                    smooth_gate(p_test[j], eps), L[j], smooth_gate(p_cal[idx], eps),
                    1 - p_cal[idx, k] * q_true[idx], alpha)
                assert Q[j, k] == Q_ref and np.isclose(w[j, k], w_ref)


def test_weights_are_kl_weights():
    """Product-form weights (Eq. 11) are proportional to exp(-tau KL(L / tau || p_eps))."""
    rng = np.random.default_rng(2)
    K, n, tau = 5, 40, 12
    G = smooth_gate(rng.dirichlet(np.ones(K), size=n + 1), 0.1)
    L = rng.multinomial(tau, G[-1])
    pt = L / tau
    kl = np.where(pt > 0, pt * (np.log(np.where(pt > 0, pt, 1)) - np.log(G)), 0).sum(1)
    a, b = np.exp(np.log(G) @ L), np.exp(-tau * kl)
    assert np.allclose(a / a.sum(), b / b.sum())


def test_proposition1_finite_quantiles():
    """tau = 1 and eps from Eq. (4): w_* <= 1 / (1 + n_k eps / K) <= alpha, so every Q_k is finite."""
    rng = np.random.default_rng(3)
    K, alpha, n_k = 4, 0.1, [120, 90, 200, 150]
    eps = eps_lower_bound(K, alpha, min(n_k))
    assert eps <= 1
    task = np.repeat(np.arange(K), n_k)
    p_cal = noisy_gate(task, K, 0.999, rng)                    # near one-hot: the worst case
    cp = TaskwiseAdaptiveCP(K, alpha, 1, eps, seed=0).calibrate(p_cal, rng.uniform(size=len(task)), task)
    Q, _, w = cp.quantiles(noisy_gate(rng.integers(K, size=500), K, 0.999, rng))
    assert (w <= 1 / (1 + np.array(n_k) * eps / K) + 1e-12).all()
    assert np.isfinite(Q).all()
    # without smoothing the same gates do produce infinite quantiles
    Q0, _, _ = TaskwiseAdaptiveCP(K, alpha, 1, 1e-9, seed=0).calibrate(
        p_cal, rng.uniform(size=len(task)), task).quantiles(noisy_gate(rng.integers(K, size=500), K, 0.999, rng))
    assert np.isinf(Q0).any()


def _coverage_by_task(sharp, tau, eps, trials, rng, K=3, n_k=(80, 120, 60), alpha=0.1):
    """One test point per task and trial; returns coverage of the true (k, y) for each task."""
    task_cal = np.repeat(np.arange(K), n_k)
    hits = np.zeros(K)
    for _ in range(trials):
        task = np.concatenate([task_cal, np.arange(K)])
        p = noisy_gate(task, K, sharp, rng)
        q_true = rng.beta(1 + 2 * task, 2)                     # head confidence differs by task
        cp = TaskwiseAdaptiveCP(K, alpha, tau, eps, seed=int(rng.integers(1 << 31)))
        cp.calibrate(p[:-K], q_true[:-K], task_cal)
        Q, _, _ = cp.quantiles(p[-K:])
        hits += 1 - p[-K:][np.arange(K), np.arange(K)] * q_true[-K:] <= Q[np.arange(K), np.arange(K)]
    return hits / trials


def test_theorem1_task_conditional_coverage():
    """Exchangeable data within each task -> coverage >= 1 - alpha for every task, good gate or bad."""
    rng = np.random.default_rng(4)
    trials, alpha = 2000, 0.1
    se = np.sqrt(alpha * (1 - alpha) / trials)
    for sharp, tau, eps in [(0.8, 1, 0.5), (0.8, 20, 0.2), (0.1, 5, 0.3)]:
        cov = _coverage_by_task(sharp, tau, eps, trials, rng)
        print(f"  gate sharpness {sharp}, tau {tau}, eps {eps}: coverage per task {cov.round(4)} "
              f"(target >= {1 - alpha - 3 * se:.4f})")
        assert (cov >= 1 - alpha - 3 * se).all()


def test_predict_sets_is_union_over_tasks():
    rng = np.random.default_rng(5)
    K, sizes, n, m = 3, [4, 2, 5], 90, 30
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    ct = np.repeat(np.arange(K), sizes)
    task = rng.integers(K, size=n)
    p_cal, p_test = noisy_gate(task, K, 0.7, rng), noisy_gate(rng.integers(K, size=m), K, 0.7, rng)
    q_test = np.concatenate([rng.dirichlet(np.ones(s), size=m) for s in sizes], axis=1)
    cp = TaskwiseAdaptiveCP(K, 0.1, 3, 0.4, seed=0).calibrate(p_cal, rng.uniform(size=n), task)
    mask, Q, _, _ = cp.predict_sets(p_test, q_test, ct)
    for j in range(m):
        for k in range(K):
            for y in range(sizes[k]):
                assert mask[j, offsets[k] + y] == (1 - p_test[j, k] * q_test[j, offsets[k] + y] <= Q[j, k])


def test_uniform_is_taskwise_split_cp():
    rng = np.random.default_rng(6)
    K, n = 3, 200
    task = rng.integers(K, size=n)
    p_cal, q_true = noisy_gate(task, K, 0.7, rng), rng.uniform(size=n)
    cp = TaskwiseAdaptiveCP(K, 0.1, uniform=True).calibrate(p_cal, q_true, task)
    Q, _, _ = cp.quantiles(noisy_gate(rng.integers(K, size=5), K, 0.7, rng))
    for k in range(K):
        assert (Q[:, k] == split_quantile(1 - p_cal[task == k, k] * q_true[task == k], 0.1)).all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
