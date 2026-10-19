"""Metrics for prediction sets over the global label space {(k, y)}."""
import numpy as np


def class_task_map(offsets):
    """offsets (K+1,) -> (C,) array giving the task of each global class."""
    return np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))


def _mean(x):
    return float(np.mean(x)) if len(x) else np.nan


def evaluate_sets(mask, Q, L, w_test, p, q, task, label, offsets):
    """One row per task plus an 'all' row.

    coverage      A: true (k, y) in the set  (per task: the quantity bounded by Theorem 1;
                  pilot M1 on the 'all' row, c_k on task rows, FSC = min over task rows)
    task_cov      B: true task k in T(x) = {t : some (t, y) in the set}  (pilot M2)
    label_given_task  coverage / task_cov = sum A / sum B (same denominator); NaN if no B  (M3)
    size          |C|: number of (k, y) pairs in the set
    tasks_in_set  |T|: number of tasks with at least one label in the set
    inf_own/any   share of test points whose own-task / any Q_k is +inf
    inf_q         share of the (test point, task) quantiles Q_k(x) that are +inf
    inf_q_task    task rows only: share of all test points whose Q_k for this task is +inf
    all_finite    share of test points whose K quantiles are all finite
    size_finite, tasks_in_set_finite  |C|, |T| over those test points only
    w_test_own    mean weight w_* of the test point in its own task's quantile
    cov_L_true/other  coverage when the multinomial draw L favours the true task / another one
    n_L{r}, cov_L{r}  size and coverage of the bin L_{j,k} = r (k the true task), r = 0..tau;
                  pilot M5: FSC_all = min over tasks and non-empty bins of cov_L{r}
    gate_acc      argmax_k p_k = task
    joint_top1    argmax_(k,y) p_k q_k(y) = (task, label)
    mow_acc       MoW-style: head picked by argmax gate, then argmax label
    """
    K, rows = len(offsets) - 1, np.arange(len(task))
    ct = class_task_map(offsets)
    g = offsets[task] + label
    covered, size = mask[rows, g], mask.sum(1)
    task_in = np.add.reduceat(mask.astype(np.int64), offsets[:-1], axis=1) > 0  # (m, K)
    tasks_in_set, task_covered = task_in.sum(1), task_in[rows, task]
    inf_own, inf_any = np.isinf(Q[rows, task]), np.isinf(Q).any(1)
    inf_q, finite = np.isinf(Q).mean(1), ~inf_any
    r = p.argmax(1)
    joint_top1 = (p[:, ct] * q).argmax(1) == g
    mow_pred = np.empty(len(task), dtype=np.int64)
    for k in range(K):
        sel = r == k
        mow_pred[sel] = offsets[k] + q[sel, offsets[k]:offsets[k + 1]].argmax(1)
    L_true = L.argmax(1) == task
    Lk = L[rows, task]
    tau = int(round(L.sum(1).max())) if len(task) else 0

    out = []
    for name, sel in [(k, task == k) for k in range(K)] + [("all", np.ones(len(task), dtype=bool))]:
        cov, tcov = _mean(covered[sel]), _mean(task_covered[sel])
        bins = {}
        for r in range(tau + 1):
            b = sel & (Lk == r)
            bins.update({f"n_L{r}": int(b.sum()), f"cov_L{r}": _mean(covered[b])})
        out.append(dict(
            task=name, n_test=int(sel.sum()),
            coverage=cov, task_cov=tcov, label_given_task=cov / tcov if tcov > 0 else np.nan,
            size=_mean(size[sel]),
            size_median=float(np.median(size[sel])) if sel.any() else np.nan,
            tasks_in_set=_mean(tasks_in_set[sel]),
            inf_own=_mean(inf_own[sel]), inf_any=_mean(inf_any[sel]), inf_q=_mean(inf_q[sel]),
            inf_q_task=_mean(np.isinf(Q[:, name])) if name != "all" else np.nan,
            all_finite=_mean(finite[sel]),
            size_finite=_mean(size[sel & finite]), tasks_in_set_finite=_mean(tasks_in_set[sel & finite]),
            w_test_own=_mean(w_test[rows, task][sel]),
            frac_L_true=_mean(L_true[sel]),
            cov_L_true=_mean(covered[sel & L_true]), cov_L_other=_mean(covered[sel & ~L_true]),
            gate_acc=_mean((r == task)[sel]), joint_top1=_mean(joint_top1[sel]),
            mow_acc=_mean((mow_pred == g)[sel]), **bins))
    return out
