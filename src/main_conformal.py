"""Conformal part of Algorithms B and C, from the cache written by main_forward.py.

python src/main_conformal.py --run my_run [--tau 1 5 20] [--reps 20] [--alpha 0.05 0.1 ...]

Rep 0 uses the frozen D_cal / D_test split.  Further reps redraw that partition among the non-fit
samples with the same n_k (the fitted predictor does not depend on it).  Besides the adaptive
method, unweighted task-wise split CP is reported as `uniform`.  For several alphas, each test
point's multinomial draw L and the frozen scores are shared by all levels.
"""
import argparse
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from conformal import TaskwiseAdaptiveCP, sets_from_quantiles
from metrics import class_task_map, evaluate_sets
from splits import CAL, TEST, draw_cal

SUMMARY = ['coverage', 'task_cov', 'label_given_task', 'size', 'tasks_in_set', 'inf_own', 'inf_q',
           'all_finite', 'gate_acc', 'mow_acc']


def run(cache, alpha, taus, eps, reps=1, seed=0, uniform=True, cal_rule='half'):
    """`cache`: the arrays of cache.npz; `alpha`: one level or a list.  Returns one row per
    (method, tau, rep, alpha, task)."""
    alphas = np.atleast_1d(np.asarray(alpha, dtype=np.float64))
    task, label, p, q, offsets = (cache[k] for k in ['task', 'label', 'p', 'q', 'offsets'])
    K, ct = len(offsets) - 1, class_task_map(offsets)
    q_true = q[np.arange(len(task)), offsets[task] + label]
    methods = [('adaptive', tau) for tau in taus] + ([('uniform', 0)] if uniform else [])
    rows = []
    bar = tqdm(total=reps * len(methods), desc='Conformal')
    for rep in range(reps):
        role = cache['role'] if rep == 0 else draw_cal(task, cache['role'], K, np.random.default_rng([seed, rep, 0]),
                                                       cal_rule)
        cal, test = role == CAL, role == TEST
        n_cal = [int((cal & (task == k)).sum()) for k in range(K)]
        for method, tau in methods:
            bar.set_postfix(rep=rep, method=method, tau=tau)
            cp = TaskwiseAdaptiveCP(K, alphas[0], max(tau, 1), eps, uniform=method == 'uniform',
                                    seed=[seed, rep, 1]).calibrate(p[cal], q_true[cal], task[cal])
            Q, L, w = cp.quantiles(p[test], alphas)  # one draw of L for all alphas
            for a, Q_a in tqdm(list(zip(alphas, Q)), desc='alpha', leave=False):
                mask = sets_from_quantiles(p[test], q[test], ct, Q_a)
                for r in evaluate_sets(mask, Q_a, L, w, p[test], q[test], task[test], label[test], offsets):
                    rows.append(dict(method=method, tau=tau, eps=eps, alpha=float(a), rep=rep,
                                     n_cal=n_cal[r['task']] if r['task'] != 'all' else int(cal.sum()),
                                     min_n_cal=min(n_cal), **r))
            bar.update()
    bar.close()
    return pd.DataFrame(rows)


def main():
    ap = config.add_common_args(argparse.ArgumentParser())
    ap.add_argument('--alpha', type=float, nargs='+', default=None,
                    help='one or more levels; default: the alpha used in main_fit.py')
    ap.add_argument('--tau', type=int, nargs='+', default=[1])
    ap.add_argument('--eps', type=float, default=None, help='ablation only; default: the frozen eps')
    ap.add_argument('--reps', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    out = config.run_dir(a)
    log = config.create_log(out, 'log_conformal.txt')
    frozen = config.load_json(os.path.join(out, 'config.json'))
    alphas = [frozen['alpha']] if a.alpha is None else a.alpha
    eps = frozen['eps']
    if a.eps is not None and a.eps != eps:
        log.warning(f'eps overridden ({eps:.6f} -> {a.eps}): an ablation. The guarantee needs eps '
                    'to be fixed without looking at calibration or test data.')
        eps = a.eps

    if frozen.get('gate_algo') == 'A2' and any(t != frozen['tau'] for t in a.tau):
        log.warning(f"the gate was trained (Alg. A2) with tau = {frozen['tau']}; other values of --tau are "
                    'an ablation, since tau belongs to the fitted configuration (Assumption 1).')

    cache = np.load(os.path.join(out, 'cache.npz'))
    df = run(cache, alphas, a.tau, eps, a.reps, a.seed, cal_rule=frozen.get('cal_rule', 'eq8'))
    names = {k: t for k, t in enumerate(cache['tasks'])}
    df['task'] = df['task'].map(lambda t: names.get(t, t))
    df.to_csv(os.path.join(out, 'results.csv'), index=False)
    n_cal = df[(df.rep == 0) & (df.task != 'all')].drop_duplicates('task').set_index('task')['n_cal']
    log.info(f'n_k = {n_cal.to_dict()}; min_k n_k = {n_cal.min()}')
    summary = df.groupby(['method', 'tau', 'alpha', 'task'], sort=False)[SUMMARY].mean()
    log.info(f'alphas = {alphas}, eps = {eps:.6f}, reps = {a.reps}; means over reps\n{summary.round(4).to_string()}')


if __name__ == '__main__':
    main()
