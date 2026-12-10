"""Per-sample scores on D_test, shared by every method of the comparison table.

For each test image with task t and label y, given log-probabilities over every task's classes
(log_softmax of each head, concatenated in task order) and the gate's top task r:

* `correct` : the gate picks the head (r == t) and that head's argmax is y   (the table's accuracy)
* `correct_true` : the argmax of the true task's head is y                    (true-head sanity table)
* `ce` : -log q_t(y | x) with the true task's head                           (for the fairness metric)

Gate-free routing, the protocol of the static-merging rows (the merged model picks the task itself
from its own head outputs; only `run` records it, since it needs every head's raw logits):

* `correct_conf`  : head k* = argmax_k max_c softmax(head_k)_c, and that head's argmax is y
* `correct_joint` : argmax of one softmax over the concatenated logits of all heads is class y of task t

Heads with identical weights (SVHN and MNIST: the same ten digits and templates) always tie, and the
argmax takes the first.  `summary(..., canon)` therefore counts a route to a head identical to the
true task's head as a route to the true task: the prediction is then the true head's.

`scores_from_logprobs` turns one batch into these arrays; `summary` aggregates them per task.
"""
import json
import os

import numpy as np
import torch
from tqdm import tqdm

FIELDS = ['task', 'label', 'route', 'correct', 'correct_true', 'ce']
SELF_FIELDS = ['route_conf', 'correct_conf', 'route_joint', 'correct_joint']  # written by `run` only
SELF_ROUTES = ('conf', 'joint')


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


def self_routes(task, label, logits, offsets):
    """Gate-free routing from raw per-head logits (B, C_total): both rules of the module docstring."""
    task, label, logits = np.asarray(task), np.asarray(label), np.asarray(logits)
    K, rows = len(offsets) - 1, np.arange(len(task))
    blocks = [logits[:, offsets[k]:offsets[k + 1]] for k in range(K)]
    # max_c softmax(l)_c = 1 / sum_c exp(l_c - max l)
    conf = np.stack([1.0 / np.exp(b - b.max(1, keepdims=True)).sum(1) for b in blocks], 1)
    route_conf = conf.argmax(1)
    pred = np.stack([b.argmax(1) for b in blocks], 1)
    joint = logits.argmax(1)
    route_joint = np.searchsorted(offsets, joint, side='right') - 1
    return dict(route_conf=route_conf, correct_conf=(route_conf == task) & (pred[rows, route_conf] == label),
                route_joint=route_joint, correct_joint=(route_joint == task) & (joint - offsets[route_joint] == label))


def head_canon(weights):
    """canon[k] = first task whose head weights equal those of task k."""
    canon = []
    for k, w in enumerate(weights):
        canon.append(next(j for j in range(k + 1) if weights[j].shape == w.shape and torch.equal(weights[j], w)))
    return np.array(canon)


def concat(parts):
    return {f: np.concatenate([p[f] for p in parts]) for f in parts[0]}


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
        logits = [head(h).float() for head in heads]
        logp = torch.cat([lg.log_softmax(1) for lg in logits], dim=1)
        part = scores_from_logprobs(t.numpy(), y.numpy(), p.argmax(1).cpu().numpy(), logp.cpu().numpy(), offsets)
        part.update(self_routes(t.numpy(), y.numpy(), torch.cat(logits, dim=1).cpu().numpy(), offsets))
        parts.append(part)
    assert start == len(gate_p), (start, len(gate_p))
    return concat(parts)


def summary(scores, tasks, canon=None):
    """Per-task accuracies (in %) and their average over tasks; `canon` (head_canon) merges identical heads
    for the gate-free routes."""
    out = {}
    for k, name in enumerate(tasks):
        sel = scores['task'] == k
        out[name] = dict(n=int(sel.sum()), acc=100 * float(scores['correct'][sel].mean()),
                         acc_true=100 * float(scores['correct_true'][sel].mean()),
                         route_acc=100 * float((scores['route'][sel] == k).mean()))
        for r in SELF_ROUTES:
            if f'correct_{r}' in scores:
                route, correct = scores[f'route_{r}'], scores[f'correct_{r}']
                hit = route == scores['task']
                if canon is not None:
                    hit = canon[route] == canon[scores['task']]
                    correct = correct | (hit & scores['correct_true'])
                out[name][f'acc_{r}'] = 100 * float(correct[sel].mean())
                out[name][f'route_acc_{r}'] = 100 * float(hit[sel].mean())
    keys = [k for k in out[tasks[0]] if k.startswith('acc')]
    out['Avg'] = {k: float(np.mean([out[t][k] for t in tasks])) for k in keys}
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
        return {f: z[f] for f in FIELDS + SELF_FIELDS if f in z.files}


def from_cache(cache_path):
    """Scores of a MoW-CP run (main_forward.py's cache.npz), restricted to its D_test rows."""
    from splits import TEST
    c = np.load(cache_path)
    test = c['role'] == TEST
    logp = np.log(np.maximum(c['q'][test], np.finfo(np.float32).tiny))  # float32 softmax can underflow to 0
    return scores_from_logprobs(c['task'][test], c['label'][test], c['p'][test].argmax(1), logp, c['offsets'])
