"""Pilot report: combine the per-seed results.csv files into the pilot tables and plots.

python src/report.py --runs pilot_s0 pilot_s1 pilot_s2 pilot_s3 pilot_s4 --tau 2 --out outputs/pilot_report

Each run is one seed (its own split, gate and static merge), run through main_fit.py,
main_forward.py and main_conformal.py with several --alpha.  Rows of the chosen method and tau
from rep 0 are used.  Seed statistics are mean and sample sd; FSC is the minimum over tasks
within a seed, then averaged; so is FSC_all = min over tasks k and non-empty bins r of c_{k,r}, the
coverage of the test points of task k whose multinomial draw puts L_{j,k} = r on k (pilot M5).

Writes to --out: split_sizes.csv, accuracy.csv / .md, coverage.csv, efficiency.csv,
inf_quantiles.csv, fsc_all_bins.csv, coverage_tuple.png, coverage_task.png,
coverage_label_given_task.png, fsc.png, fsc_all.png, fsc_compare.png.  Coverage plots start at --ymin.
"""
import argparse
import json
import os
import re

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

POOLED = {  # results.csv column on the 'all' row: plot title
    'coverage': 'Tuple coverage',
    'task_cov': 'Task coverage',
    'label_given_task': 'Label coverage given task inclusion',
}
PLOT_FILES = {'coverage': 'coverage_tuple.png', 'task_cov': 'coverage_task.png',
              'label_given_task': 'coverage_label_given_task.png'}
EFFICIENCY = ['size', 'tasks_in_set', 'inf_q', 'inf_any', 'all_finite', 'size_finite', 'tasks_in_set_finite']
BIN_STYLES = [':', '--', '-', '-.']  # linestyle of the bin r = L_{j,k} in fsc_all.png


def load(out_root, runs, method='adaptive', tau=2):
    """The rows of every run, the split sizes and the task order (from the first run)."""
    frames, sizes, tasks = [], [], None
    for run in runs:
        d = os.path.join(out_root, run)
        df = pd.read_csv(os.path.join(d, 'results.csv'))
        df = df[(df.method == method) & (df.tau == tau) & (df.rep == 0)]
        if df.empty:
            raise ValueError(f'{run}: no rows with method={method}, tau={tau}, rep=0 in results.csv')
        frames.append(df.assign(run=run, alpha=df['alpha'].round(6)))
        with open(os.path.join(d, 'config.json')) as f:
            cfg = json.load(f)
        tasks = tasks or list(cfg['tasks'])
        for k, t in enumerate(cfg['tasks']):
            fit, cal, test = (cfg['sizes'][r][k] for r in ('fit', 'cal', 'test'))
            sizes.append(dict(run=run, seed=cfg.get('seed'), task=t, N_k=fit + cal + test, U_k=fit, n_k=cal, T_k=test))
    df = pd.concat(frames, ignore_index=True)
    df['task'] = df['task'].astype(str)
    return df, pd.DataFrame(sizes), tasks


def bins(df):
    """The bins r = L_{j,k} present in `df` (columns cov_L<r> with at least one value)."""
    return sorted(int(m[1]) for c in df.columns if (m := re.fullmatch(r'cov_L(\d+)', c)) and df[c].notna().any())


def per_seed(df, tasks):
    """(run, alpha) rows: the pooled metrics, c_k for every task and FSC = min_k c_k; when the
    results have the L bins, also c_{k,r} (columns c_<task>_r<r>) and FSC_all = min over non-empty bins."""
    pooled = df[df.task == 'all'].set_index(['run', 'alpha'])[list(POOLED) + EFFICIENCY]
    rows = df[df.task.isin(tasks)].set_index(['run', 'alpha', 'task'])
    ck = rows['coverage'].unstack('task')[tasks]
    out = pooled.join(ck.add_prefix('c_')).assign(FSC=ck.min(axis=1))
    if not bins(df):
        return out
    ckr = pd.concat([rows[f'cov_L{r}'].unstack('task')[tasks].add_prefix('c_').add_suffix(f'_r{r}')
                     for r in bins(df)], axis=1)
    return out.join(ckr).assign(FSC_all=ckr.min(axis=1))  # skips empty bins (NaN)


def bin_sizes(df, tasks):
    """|J_{k,r}| per task and bin r (independent of alpha): mean and min over seeds."""
    rows = df[df.task.isin(tasks)].drop_duplicates(['run', 'task']).set_index(['run', 'task'])
    n = rows[[f'n_L{r}' for r in bins(df)]].rename(columns=lambda c: f'r{c[3:]}').groupby('task')
    return pd.concat({'mean': n.mean(), 'min': n.min()}, axis=1).loc[tasks]


def mean_sd(frame, by):
    """Mean and sample sd over seeds, as flat columns <col>_mean, <col>_sd."""
    agg = frame.groupby(by).agg(['mean', 'std'])
    agg.columns = [f'{c}_{"sd" if s == "std" else s}' for c, s in agg.columns]
    return agg


def accuracy_table(df, tasks):
    """Acc_k (MoW-style: head of argmax gate, then argmax label) per seed; independent of alpha."""
    acc = df[df.task.isin(tasks)].drop_duplicates(['run', 'task']).pivot(index='run', columns='task', values='mow_acc')
    acc = acc[tasks]
    acc['Avg Acc'] = acc[tasks].mean(axis=1)
    return pd.concat([acc, acc.mean().to_frame('mean').T, acc.std().to_frame('sd').T])


def accuracy_markdown(acc):
    cols = list(acc.columns)
    cells = [f'{100 * acc.loc["mean", c]:.2f} ± {100 * np.nan_to_num(acc.loc["sd", c]):.2f}' for c in cols]
    return '\n'.join(['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols), '| ' + ' | '.join(cells) + ' |'])


def _band(ax, x, mean, sd, **kw):
    sd = np.nan_to_num(sd)
    line, = ax.plot(x, mean, **kw)
    ax.fill_between(x, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1), color=line.get_color(), alpha=0.2, lw=0)


def _finish(ax, alphas, title, n_seeds, ymin=0.0):
    ax.plot(alphas, 1 - alphas, ':', color='black', label='Nominal lower bound')
    ax.set(xlabel=r'$\alpha$', ylabel='Empirical coverage', ylim=(ymin, 1), xticks=alphas,
           title=f'{title} (mean ± sd over {n_seeds} seeds)')
    ax.tick_params(axis='x', labelrotation=45)
    ax.grid(alpha=0.3)


def plot_pooled(agg, col, title, path, n_seeds, ymin=0.0):
    alphas = agg.index.to_numpy()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    _band(ax, alphas, agg[f'{col}_mean'].to_numpy(), agg[f'{col}_sd'].to_numpy(), marker='o', label=title)
    _finish(ax, alphas, title, n_seeds, ymin)
    ax.legend(loc='lower left')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fsc(agg, tasks, path, n_seeds, ymin=0.0):
    alphas = agg.index.to_numpy()
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.get_cmap('tab10').colors
    for i, t in enumerate(tasks):
        ax.plot(alphas, agg[f'c_{t}_mean'], lw=1, marker='.', color=colors[i % len(colors)], label=t)
    _band(ax, alphas, agg['FSC_mean'].to_numpy(), agg['FSC_sd'].to_numpy(), lw=2.5, color='black', marker='o',
          label=r'FSC $=\min_k \hat c_k$')
    _finish(ax, alphas, 'Task-wise tuple coverage and FSC', n_seeds, ymin)
    ax.legend(loc='lower left', fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fsc_compare(agg, path, n_seeds, ymin=0.0):
    """Only FSC_task and FSC_all (mean ± sd over seeds) against the nominal line."""
    alphas = agg.index.to_numpy()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    _band(ax, alphas, agg['FSC_mean'].to_numpy(), agg['FSC_sd'].to_numpy(), lw=2, marker='o',
          label=r'FSC$_{\rm task} = \min_k \hat c_k$')
    _band(ax, alphas, agg['FSC_all_mean'].to_numpy(), agg['FSC_all_sd'].to_numpy(), lw=2, marker='s',
          label=r'FSC$_{\rm all} = \min_{k,r} \hat c_{k,r}$')
    _finish(ax, alphas, 'FSC across tasks and gating', n_seeds, ymin)
    ax.legend(loc='lower left')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_fsc_all(agg, tasks, rs, path, n_seeds, ymin=0.0):
    """c_{k,r}: colour = task (as in fsc.png), linestyle = bin r; FSC_all in black."""
    alphas = agg.index.to_numpy()
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.get_cmap('tab10').colors
    style = {r: BIN_STYLES[i % len(BIN_STYLES)] for i, r in enumerate(rs)}
    for i, t in enumerate(tasks):
        for r in rs:
            ax.plot(alphas, agg[f'c_{t}_r{r}_mean'], lw=1, ls=style[r], color=colors[i % len(colors)])
    _band(ax, alphas, agg['FSC_all_mean'].to_numpy(), agg['FSC_all_sd'].to_numpy(), lw=2.5, color='black',
          marker='o', label=r'FSC$_{\rm all} = \min_{k,r} \hat c_{k,r}$')
    _finish(ax, alphas, r'Tuple coverage per task and gate draw, FSC$_{\rm all}$', n_seeds, ymin)
    handles = [Line2D([], [], color=colors[i % len(colors)], label=t) for i, t in enumerate(tasks)]
    handles += [Line2D([], [], color='gray', ls=style[r], label=f'$L_{{j,k}} = {r}$') for r in rs]
    ax.legend(handles=handles + ax.get_legend_handles_labels()[0], loc='lower left', fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True, help='one run directory per seed')
    ap.add_argument('--out-root', default=os.path.join(ROOT, 'outputs'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'pilot_report'))
    ap.add_argument('--method', default='adaptive')
    ap.add_argument('--tau', type=int, default=2)
    ap.add_argument('--ymin', type=float, default=0.4, help='lower end of the coverage axis')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df, sizes, tasks = load(a.out_root, a.runs, a.method, a.tau)
    n_seeds = df['run'].nunique()
    sizes.to_csv(os.path.join(a.out, 'split_sizes.csv'), index=False)

    acc = accuracy_table(df, tasks)
    acc.to_csv(os.path.join(a.out, 'accuracy.csv'))
    md = accuracy_markdown(acc)
    with open(os.path.join(a.out, 'accuracy.md'), 'w') as f:
        f.write(md + '\n')

    seeds = per_seed(df, tasks)
    agg = mean_sd(seeds, 'alpha')
    rs = bins(df)
    fsc_all = [f'c_{t}_r{r}' for t in tasks for r in rs] + ['FSC_all'] if rs else []
    cov_cols = [f'{c}_{s}' for c in list(POOLED) + [f'c_{t}' for t in tasks] + ['FSC'] + fsc_all
                for s in ('mean', 'sd')]
    cov = agg[cov_cols].assign(label_given_task_defined=seeds['label_given_task'].notna().groupby('alpha').sum())
    cov.to_csv(os.path.join(a.out, 'coverage.csv'))
    agg[[f'{c}_{s}' for c in EFFICIENCY for s in ('mean', 'sd')]].to_csv(os.path.join(a.out, 'efficiency.csv'))
    inf = mean_sd(df[df.task.isin(tasks)][['alpha', 'task', 'inf_q_task', 'inf_own']], ['alpha', 'task'])
    inf.to_csv(os.path.join(a.out, 'inf_quantiles.csv'))

    for col, title in POOLED.items():
        plot_pooled(agg, col, title, os.path.join(a.out, PLOT_FILES[col]), n_seeds, a.ymin)
    plot_fsc(agg, tasks, os.path.join(a.out, 'fsc.png'), n_seeds, a.ymin)
    if rs:
        bin_sizes(df, tasks).to_csv(os.path.join(a.out, 'fsc_all_bins.csv'))
        plot_fsc_all(agg, tasks, rs, os.path.join(a.out, 'fsc_all.png'), n_seeds, a.ymin)
        plot_fsc_compare(agg, os.path.join(a.out, 'fsc_compare.png'), n_seeds, a.ymin)
    else:
        print('results.csv has no L bins (cov_L<r>): rerun main_conformal.py for FSC_all')

    min_n = sizes.groupby('run')['n_k'].min()
    alphas, K, eps = agg.index.to_numpy(), len(tasks), float(df['eps'].iloc[0])
    bound = (1 - alphas.min()) / alphas.min() * (K / eps) ** a.tau
    print(f'{n_seeds} seeds, K = {K}, tau = {a.tau}, eps = {eps}')
    print(f'min_k n_k per seed: {min_n.to_dict()}  (sufficient bound for finite quantiles: {bound:,.0f})')
    print(f'\nAccuracy (%):\n{md}\n')
    show = ['coverage_mean', 'task_cov_mean', 'label_given_task_mean', 'FSC_mean'] + (['FSC_all_mean'] if rs else [])
    print(f'Coverage (means over seeds):\n{cov[show].round(4).to_string()}\n')
    show = ['size_mean', 'tasks_in_set_mean', 'inf_q_mean', 'all_finite_mean', 'size_finite_mean']
    print(f'Efficiency (means over seeds):\n{agg[show].round(4).to_string()}\n')
    print(f'Written to {a.out}')


if __name__ == '__main__':
    main()
