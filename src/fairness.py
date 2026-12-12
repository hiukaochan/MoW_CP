"""Fairness metrics of the comparison table.

`fairness` is the metric of FairMerging (Liu et al., ICML 2026, Sec. 3.3, Eq. 4-5).

Within task k every class a is a subgroup.  The excess loss of the merged model on class a is
E(a) = L(theta_M; D_a) - L(theta_k; D_a), the mean cross-entropy of the merged model minus that
of the task's own fine-tuned model, both with the true task's head, over the D_test images of
class a.  F(D_k) = max_{a, a'} |E(a) - E(a')| = max_a E(a) - min_a E(a); classes without test
images are skipped.  The table's Fairness column is the mean of F(D_k) over the K tasks (lower
is better), computed per seed.

`accuracy_entropy` is H_fair, the normalized entropy of the task-wise accuracies (our paper, Eq. 31):
H_fair = -(1 / log K) sum_k pi_k log pi_k with pi_k = A_k / sum_j A_j.  It lies in [0, 1], equals 1
when every task has the same accuracy (higher is better), and does not depend on the level of the
accuracies, so it has to be read next to Avg.
"""
import numpy as np


def class_means(task, label, ce, k):
    """{class: mean CE} over the rows of task k."""
    sel = task == k
    labels, ces = label[sel], ce[sel]
    return {int(a): float(ces[labels == a].mean()) for a in np.unique(labels)}


def task_fairness(scores, ref, k):
    """F(D_k) from the merged model's scores and the fine-tuned reference's scores (same D_test)."""
    m = class_means(scores['task'], scores['label'], scores['ce'], k)
    r = class_means(ref['task'], ref['label'], ref['ce'], k)
    E = np.array([m[a] - r[a] for a in m if a in r and np.isfinite(m[a]) and np.isfinite(r[a])])
    return float(E.max() - E.min()) if len(E) else float('nan')


def fairness(scores, ref, K):
    """(mean over tasks of F(D_k), [F(D_k) for every task])."""
    per_task = [task_fairness(scores, ref, k) for k in range(K)]
    return float(np.nanmean(per_task)), per_task


def accuracy_entropy(acc):
    """H_fair of the K task accuracies (percent or fractions); 0 log 0 = 0.

    nan when it is undefined: an accuracy is missing, every accuracy is 0, or K < 2."""
    acc = np.asarray(acc, float)
    if acc.size < 2 or not np.isfinite(acc).all() or acc.sum() <= 0:
        return float('nan')
    pi = acc / acc.sum()
    pi = pi[pi > 0]
    return float(-(pi * np.log(pi)).sum() / np.log(acc.size))
