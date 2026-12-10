"""Per-sample scores on D_test, shared by every method of the comparison table.

For each test image with task t and label y, given log-probabilities over every task's classes
(log_softmax of each head, concatenated in task order) and the gate's top task r:

* `correct` : the gate picks the head (r == t) and that head's argmax is y   (the table's accuracy)
* `correct_true` : the argmax of the true task's head is y                    (true-head sanity table)
* `ce` : -log q_t(y | x) with the true task's head                           (for the fairness metric)

`scores_from_logprobs` turns one batch into these arrays; `summary` aggregates them per task.
"""
import json
import os

import numpy as np
import torch
from tqdm import tqdm

FIELDS = ['task', 'label', 'route', 'correct', 'correct_true', 'ce']


def scores_from_logprobs(task, label, route, logp, offsets):
    """Numpy arrays for one batch; `logp` (B, C_total) holds per-head log-probabilities."""
    task, label, route = np.asarray(task), np.asarray(label), np.asarray(route)
    logp = np.asarray(logp)
    K, rows = len(offsets) - 1, np.arange(len(task))
    pred_gate = np.full(len(task), -1)
    pred_true = np.full(len(task), -1)
    for k in range(K):
        block = logp[:, offsets[k]:offsets[k + 1]]
        sel = route == k
        pred_gate[sel] = block[sel].argmax(1)
        sel = task == k
        pred_true[sel] = block[sel].argmax(1)
    return dict(task=task, label=label, route=route,
                correct=(route == task) & (pred_gate == label),
                correct_true=pred_true == label,
                ce=-logp[rows, offsets[task] + label])


def concat(parts):
    return {f: np.concatenate([p[f] for p in parts]) for f in FIELDS}


@torch.no_grad()
def run(features, heads, loader, gate_p, device, desc='Eval'):
    """Score `features(x, p) -> h(x)` on the rows of `loader` (yielding (image, task, label), no
    shuffling); `gate_p` (N, K) are the gate probabilities of those rows, in the same order."""
    offsets = np.concatenate([[0], np.cumsum([h.weight.shape[0] for h in heads])])
    heads = [h.to(device).eval() for h in heads]
    parts, start = [], 0
    for x, t, y in tqdm(loader, desc=desc):
        p = torch.as_tensor(gate_p[start:start + len(t)], device=device)
        start += len(t)
        h = features(x.to(device), p)
        logp = torch.cat([head(h).float().log_softmax(1) for head in heads], dim=1)
        parts.append(scores_from_logprobs(t.numpy(), y.numpy(), p.argmax(1).cpu().numpy(),
                                          logp.cpu().numpy(), offsets))
    assert start == len(gate_p), (start, len(gate_p))
    return concat(parts)


def summary(scores, tasks):
    """Per-task accuracies (in %) and their average over tasks."""
    out = {}
    for k, name in enumerate(tasks):
        sel = scores['task'] == k
        out[name] = dict(n=int(sel.sum()), acc=100 * float(scores['correct'][sel].mean()),
                         acc_true=100 * float(scores['correct_true'][sel].mean()),
                         route_acc=100 * float((scores['route'][sel] == k).mean()))
    out['Avg'] = dict(acc=float(np.mean([out[t]['acc'] for t in tasks])),
                      acc_true=float(np.mean([out[t]['acc_true'] for t in tasks])))
    return out


def save(out_dir, scores, tasks, extra=None):
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, 'scores.npz'), **scores)
    metrics = dict(summary(scores, tasks), tasks=list(tasks), **(extra or {}))
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    return metrics


def load(out_dir):
    with np.load(os.path.join(out_dir, 'scores.npz')) as z:
        return {f: z[f] for f in FIELDS}


def from_cache(cache_path):
    """Scores of a MoW-CP run (main_forward.py's cache.npz), restricted to its D_test rows."""
    from splits import TEST
    c = np.load(cache_path)
    test = c['role'] == TEST
    logp = np.log(np.maximum(c['q'][test], np.finfo(np.float32).tiny))  # float32 softmax can underflow to 0
    return scores_from_logprobs(c['task'][test], c['label'][test], c['p'][test].argmax(1), logp, c['offsets'])
