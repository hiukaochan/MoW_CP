"""Task-wise adaptive conformal prediction over the global label space (spec Alg. B and C).

Ported from MoE_CP/moecp/conformal.py; what changes is that the label is a pair (task, class),
the quantile is computed per task, and the weights use the smoothed gate p_eps.

For a test point x with gate p = p(x) and head probabilities q_k(. | x):
  1. L ~ Multinomial(tau, p_eps(x)), drawn once                                   Eq. (9)
  2. per task k: log A_i = sum_a L_a log p_eps,a(X_i) over task-k cal points,
     log A_* likewise for x; weights normalised over cal + test                   Eqs. (10)-(11)
  3. Q_k = (1-alpha)-quantile of sum_i w_i delta_{s_i} + w_* delta_{+inf}         Eq. (12)
  4. C(x) = union_k {(k, y) : 1 - p_k q_k(y | x) <= Q_k}                          Eq. (13)

The original gate p enters the scores only; p_eps enters the randomization and weights only.
"""
import numpy as np


def smooth_gate(p, eps):
    """p_eps = (1 - eps) p + eps / K.  Eq. (3)."""
    p = np.asarray(p, dtype=np.float64)
    return (1 - eps) * p + eps / p.shape[-1]


def eps_lower_bound(K, alpha, n_min):
    """Smallest eps for which every Q_k is finite when tau = 1.  Eq. (4); > 1 means infeasible."""
    return K * (1 - alpha) / (alpha * n_min)


def score(p_k, q):
    """S(x, (k, y)) = 1 - p_k(x) q_k(y | x).  Eq. (7)."""
    return 1 - np.asarray(p_k, dtype=np.float64) * np.asarray(q, dtype=np.float64)


def draw_counts(p_eps, tau, rng):
    """L ~ Multinomial(tau, p_eps), row-wise.  Eq. (9)."""
    p = np.atleast_2d(np.asarray(p_eps, dtype=np.float64))
    p = p / p.sum(1, keepdims=True)  # guard against float drift
    return rng.multinomial(int(tau), p)


def weighted_quantiles(scores_sorted, logw_cal, logw_test, alphas):
    """Row-wise (1-alpha)-quantiles of sum_i w_i delta_{S_i} + w_test delta_{+inf}, for each alpha.

    `scores_sorted` (n,) ascending; `logw_cal` (m, n) unnormalized log-weights in the same order;
    `logw_test` (m,).  Normalization includes the test weight (Eq. 11).  Returns (Q, w_test) with
    Q of shape (len(alphas), m), +inf where the cal mass never reaches 1 - alpha.  The weights do
    not depend on alpha, so they are computed once for all levels.
    """
    alphas = np.atleast_1d(np.asarray(alphas, dtype=np.float64))
    m, n = logw_cal.shape
    if n == 0:
        return np.full((len(alphas), m), np.inf), np.ones(m)
    mx = np.maximum(logw_cal.max(1), logw_test)  # log-space stabilization
    w_cal, w_test = np.exp(logw_cal - mx[:, None]), np.exp(logw_test - mx)
    total = w_cal.sum(1) + w_test
    cum = np.cumsum(w_cal, axis=1)
    Q = np.empty((len(alphas), m))
    for a, alpha in enumerate(alphas):
        reach = cum >= ((1 - alpha - 1e-12) * total)[:, None]
        Q[a] = np.where(reach[:, -1], scores_sorted[reach.argmax(1)], np.inf)
    return Q, w_test / total


def weighted_quantile(scores_sorted, logw_cal, logw_test, alpha):
    """`weighted_quantiles` for a single alpha: returns (Q (m,), w_test (m,))."""
    Q, w_test = weighted_quantiles(scores_sorted, logw_cal, logw_test, [alpha])
    return Q[0], w_test


def sets_from_quantiles(p_test, q_test, class_task, Q, chunk=4096):
    """C(x) = union_k {(k, y) : 1 - p_k q_k(y | x) <= Q_k}  (Eq. 13) as a mask (m, C).

    `q_test` (m, C): the K heads' probabilities side by side; `class_task` (C,) maps each global
    class to its task; `Q` (m, K)."""
    p_test = np.asarray(p_test)
    mask = np.empty(np.shape(q_test), dtype=bool)
    for s in range(0, len(mask), chunk):
        sl = slice(s, s + chunk)
        mask[sl] = score(p_test[sl][:, class_task], q_test[sl]) <= Q[sl][:, class_task]
    return mask


def split_quantile(scores, alpha):
    """Standard split-CP quantile: the ceil((n+1)(1-alpha))-th smallest score."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else np.sort(scores)[k - 1]


class TaskwiseAdaptiveCP:
    """Alg. B (`calibrate`) and Alg. C (`quantiles`, `predict_sets`).

    `uniform=True` drops the gate weighting: every Q_k is then the plain split-CP quantile of
    task k's calibration scores (a reference method, not part of the spec).
    """

    def __init__(self, K, alpha=0.1, tau=1, eps=1.0, uniform=False, seed=0):
        assert 0 < eps <= 1 and int(tau) >= 1
        self.K, self.alpha, self.tau, self.eps = K, alpha, int(tau), eps
        self.uniform, self.rng = uniform, np.random.default_rng(seed)

    def calibrate(self, p_cal, q_true, task):
        """`p_cal` (n, K) gate; `q_true` (n,) = q_task(Y | X); `task` (n,) task index."""
        p_cal, task = np.asarray(p_cal, dtype=np.float64), np.asarray(task)
        self.scores_, self.logp_ = [], []
        for k in range(self.K):
            idx = np.flatnonzero(task == k)
            s = score(p_cal[idx, k], np.asarray(q_true)[idx])
            order = np.argsort(s, kind="stable")
            self.scores_.append(s[order])
            self.logp_.append(np.log(smooth_gate(p_cal[idx][order], self.eps)))
        return self

    def quantiles(self, p_test, alphas=None, chunk=512):
        """Returns Q, the multinomial counts L (m, K) and the test weights w_* (m, K).

        L is drawn once per test point.  With `alphas=None`, Q (m, K) is for `self.alpha`; with a
        list of levels, Q is (len(alphas), m, K) and every level reuses the same draw of L."""
        single = alphas is None
        alphas = np.atleast_1d(self.alpha if single else np.asarray(alphas, dtype=np.float64))
        p_eps = smooth_gate(np.atleast_2d(p_test), self.eps)
        m = len(p_eps)
        L = np.zeros((m, self.K)) if self.uniform else draw_counts(p_eps, self.tau, self.rng).astype(np.float64)
        logw_test = (L * np.log(p_eps)).sum(1)
        Q, w = np.empty((len(alphas), m, self.K)), np.empty((m, self.K))
        for k in range(self.K):
            for s in range(0, m, chunk):
                sl = slice(s, s + chunk)
                Q[:, sl, k], w[sl, k] = weighted_quantiles(
                    self.scores_[k], L[sl] @ self.logp_[k].T, logw_test[sl], alphas)
        return (Q[0] if single else Q), L, w

    def predict_sets(self, p_test, q_test, class_task):
        """`q_test` (m, C): the K heads' probabilities side by side; `class_task` (C,) maps each
        global class to its task.  Returns the set membership mask (m, C), then Q, L, w_*."""
        Q, L, w = self.quantiles(p_test)
        return sets_from_quantiles(p_test, q_test, class_task, Q), Q, L, w
