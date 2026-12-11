"""The comparison table: per-task accuracy, Avg and Fairness, mean ± sd over seeds.

python src/main_table.py --model ViT-B-32 [--seeds 0 1 2 3 4]

Reads <out-root>/<model>/<method>/s<seed>/scores.npz (main_baseline.py) and the MoW runs
<out-root>/<model>/{mow_m5,mow_m10,ours}_s<seed>/cache.npz (main_fit.py + main_forward.py), with
<out-root>/<model>/individual/s<seed>/scores.npz as the fairness reference.  Accuracy uses the head
of the gate's top task; Fairness is FairMerging's F(D) averaged over tasks (fairness.py).  Writes
table.{csv,md,tex,png}, table_long.csv and table_true_head.md (true-head accuracy, sanity only) to
<out-root>/<model>/.  Bold marks the best and underline the second best of each column.
"""
import argparse
import os

import numpy as np
import pandas as pd

import config
import evaluate
from fairness import fairness

GROUPS = [
    ('Static merging', [('Traditional MTL', 'mtl'), ('Weight Averaging', 'weight_average'), ('Fisher Merging', 'fisher'),
                        ('RegMean', 'regmean'), ('Task Arithmetic', 'task_arithmetic'), ('Ties-Merging', 'ties'),
                        ('AdaMerging', 'adamerging'), ('AdaMerging++', 'adamergingpp')]),
    ('Dynamic merging', [('SMILE', 'smile'), ('WEMoE', 'wemoe'), ('E-WEMoE', 'ewemoe'), ('MINGLE', 'mingle'),
                         ('FREE-Merging', 'free'), ('MoW ($m$=5)', 'mow_m5'), ('MoW ($m$=10)', 'mow_m10')]),
    (None, [('Ours', 'ours')]),
]
MOW_RUNS = {'mow_m5', 'mow_m10', 'ours'}
STATIC = {m for _, m in GROUPS[0][1]}
# Methods with no component that picks the task: their papers score each dataset with its own head (the true
# task).  Without that oracle the merged model picks the head itself (--static-route).  This covers the static
# merges and the dynamic merges whose router only mixes expert weights.  FREE-Merging's router assigns the
# task (argmax R(x), Alg. 1), and the MoW rows have a gate, so those keep the gate.
SELF_ROUTED = STATIC | {'smile', 'wemoe', 'ewemoe', 'mingle'}
ROUTE_TEXT = {'gate': "the head of the gate's top task",
              'conf': 'the head whose softmax is most confident (no gate)',
              'joint': 'the argmax of one softmax over all heads (no gate)'}
SHORT = {'SUN397': 'SUN397', 'Cars': 'Cars', 'RESISC45': 'RESISC45', 'EuroSAT': 'EuroSAT', 'SVHN': 'SVHN',
         'GTSRB': 'GTSRB', 'MNIST': 'MNIST', 'DTD': 'DTD'}


def scores_path(root, method, seed):
    if method in MOW_RUNS:
        return os.path.join(root, f'{method}_s{seed}', 'cache.npz')
    return os.path.join(root, method, f's{seed}', 'scores.npz')


def load_scores(root, method, seed):
    path = scores_path(root, method, seed)
    if not os.path.exists(path):
        return None
    return evaluate.from_cache(path) if method in MOW_RUNS else evaluate.load(os.path.dirname(path))


def load_canon(ckpt_root, model, tasks):
    """evaluate.head_canon of the task heads, or None when a head file is missing."""
    from utils import torch_load
    paths = [os.path.join(ckpt_root, model, f'head_{t}.pt') for t in tasks]
    if not all(os.path.exists(p) for p in paths):
        return None
    return evaluate.head_canon([torch_load(p).weight.detach().float().cpu() for p in paths])


def collect(root, tasks, seeds, methods, static_route='gate', canon=None):
    """Long frame: one row per (method, seed) with acc_<task>, true_<task>, Avg, AvgTrue, Fairness.

    SELF_ROUTED methods are scored with `static_route` (evaluate.py: gate, conf or joint); the other rows with the gate.
    A static run saved before the gate-free fields existed is skipped when `static_route` is not 'gate'."""
    rows = []
    for seed in seeds:
        ref = load_scores(root, 'individual', seed)
        for method in methods:
            s = load_scores(root, method, seed)
            if s is None:
                continue
            key = f'acc_{static_route}' if method in SELF_ROUTED and static_route != 'gate' else 'acc'
            summ = evaluate.summary(s, tasks, canon)
            if key not in summ['Avg']:
                print(f'skipping {method} seed {seed}: no {key} (scored before gate-free routing was saved)')
                continue
            row = dict(method=method, seed=seed, route=key[4:] or 'gate')
            for t in tasks:
                row[f'acc_{t}'], row[f'true_{t}'] = summ[t][key], summ[t]['acc_true']
            row['Avg'], row['AvgTrue'] = summ['Avg'][key], summ['Avg']['acc_true']
            if ref is not None:
                row['Fairness'], per_task = fairness(s, ref, len(tasks))
                for t, f in zip(tasks, per_task):
                    row[f'F_{t}'] = f
            else:
                row['Fairness'] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def aggregate(df, cols):
    g = df.groupby('method', sort=False)[cols]
    mean, sd, n = g.mean(), g.std(ddof=1).fillna(0.0), g.size()
    return mean, sd, n


def ranks(mean, cols, lower_better=(), decimals=2):
    """{col: (best methods, second-best methods)} among the methods present.

    Values are compared as printed, so methods that tie share the mark."""
    out = {}
    for c in cols:
        s = mean[c].dropna().round(decimals)
        levels = sorted(set(s), reverse=c not in lower_better)[:2]
        marks = [set(s.index[s == v]) for v in levels]
        out[c] = tuple(marks + [set()] * (2 - len(marks)))
    return out


def cell(mean, sd, method, c, best, fmt, kind):
    if method not in mean.index or not np.isfinite(mean.loc[method, c]):
        return '--'
    m, s = mean.loc[method, c], sd.loc[method, c]
    first, second = best[c]
    if kind == 'tex':
        txt = f'{m:{fmt}}' + r'{\scriptsize$\pm$' + f'{s:{fmt}}' + '}'
        return rf'\textbf{{{txt}}}' if method in first else rf'\underline{{{txt}}}' if method in second else txt
    txt = f'{m:{fmt}} ± {s:{fmt}}'
    return f'**{txt}**' if method in first else f'<u>{txt}</u>' if method in second else txt


def markdown(mean, sd, cols, headers, best, n):
    lines = ['| Method | ' + ' | '.join(headers) + ' |', '|---' * (len(cols) + 1) + '|']
    for group, rows in GROUPS:
        if group:
            lines.append(f'| *{group}* |' + ' |' * len(cols))
        for label, method in rows:
            seeds = f' ({n[method]} seeds)' if method in n.index and n[method] != n.max() else ''
            label = label.replace('$', '')
            lines.append(f'| {label}{seeds} | ' + ' | '.join(
                cell(mean, sd, method, c, best, '.2f', 'md') for c in cols) + ' |')
    return '\n'.join(lines)


def latex(mean, sd, cols, tasks, best):
    head = (r'\begin{tabular}{l' + 'c' * len(tasks) + 'cc}\n\\toprule\n'
            r'& \multicolumn{' + str(len(tasks)) + r'}{c}{Per-task accuracy (\%)} & \multicolumn{2}{c}{Overall} \\'
            '\n' + r'\cmidrule(lr){2-' + str(len(tasks) + 1) + r'}\cmidrule(lr){' + str(len(tasks) + 2) + '-'
            + str(len(tasks) + 3) + '}\n'
            r'Method & ' + ' & '.join(SHORT.get(t, t) for t in tasks) + r' & Avg $\uparrow$ & Fairness $\downarrow$ \\'
            '\n\\midrule\n')
    body = []
    for group, rows in GROUPS:
        if group:
            body.append(rf'\multicolumn{{{len(cols) + 1}}}{{l}}{{\textit{{{group}}}}} \\')
        for label, method in rows:
            name = rf'\textbf{{{label}}}' if method == 'ours' else r'\quad ' + label
            body.append(name + ' & ' + ' & '.join(cell(mean, sd, method, c, best, '.2f', 'tex') for c in cols) + r' \\')
        body.append(r'\midrule')
    body[-1] = r'\bottomrule'
    return head + '\n'.join(body) + '\n\\end{tabular}\n'


def figure(mean, sd, cols, headers, best, path, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels, cells, shades = [], [], []
    palette = {'Static merging': '#eef3fb', 'Dynamic merging': '#f3eefb', None: '#e8f4ea'}
    for group, rows in GROUPS:
        for label, method in rows:
            labels.append(label.replace('$', ''))
            cells.append([cell(mean, sd, method, c, best, '.2f', 'txt').replace('**', '').replace('<u>', '')
                          .replace('</u>', '') for c in cols])
            shades.append(palette[group])
    fig, ax = plt.subplots(figsize=(2.0 + 1.55 * len(cols), 0.42 * (len(labels) + 2)))
    ax.axis('off')
    tab = ax.table(cellText=cells, rowLabels=labels, colLabels=headers, loc='center', cellLoc='center')
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.5)
    for (r, c), cl in tab.get_celld().items():
        if r == 0:
            cl.set_text_props(weight='bold')
            continue
        cl.set_facecolor(shades[r - 1])
        if c >= 0:
            method = [m for _, rows in GROUPS for _, m in rows][r - 1]
            if method in best[cols[c]][0]:
                cl.set_text_props(weight='bold')
            elif method in best[cols[c]][1]:
                cl.set_text_props(style='italic')
    ax.set_title(title, loc='left', fontsize=12, weight='bold')
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='ViT-B-32')
    ap.add_argument('--tasks', type=lambda s: s.split(','), default=config.TASKS)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--out-root', default=os.path.join(config.ROOT, 'outputs'))
    ap.add_argument('--static-route', default='conf', choices=list(ROUTE_TEXT),
                    help='how the SELF_ROUTED methods (static merges, SMILE, WEMoE, E-WEMoE, MINGLE) pick the head: '
                         'gate (Alg. A gate), conf or joint (gate-free softmax argmax)')
    ap.add_argument('--ckpt-root', default=config.CKPT_ROOT, help='for the heads: identical heads count as one task')
    a = ap.parse_args(argv)
    root = os.path.join(a.out_root, a.model)
    methods = [m for _, rows in GROUPS for _, m in rows]
    canon = load_canon(a.ckpt_root, a.model, a.tasks)
    if canon is not None and len(set(canon)) < len(canon):
        print('identical heads: ' + ', '.join(f'{a.tasks[k]} = {a.tasks[c]}' for k, c in enumerate(canon) if c != k))
    df = collect(root, a.tasks, a.seeds, methods + ['individual'], a.static_route, canon)
    if df.empty:
        raise SystemExit(f'no results under {root}')
    df.to_csv(os.path.join(root, 'table_long.csv'), index=False)

    cols = [f'acc_{t}' for t in a.tasks] + ['Avg', 'Fairness']
    headers = [SHORT.get(t, t) for t in a.tasks] + ['Avg ↑', 'Fairness ↓']
    main_df = df[df.method != 'individual']
    mean, sd, n = aggregate(main_df, cols)
    best = ranks(mean, cols, lower_better=('Fairness',))
    summary = pd.concat([mean.add_suffix('_mean'), sd.add_suffix('_sd'), n.rename('n_seeds')], axis=1)
    summary.to_csv(os.path.join(root, 'table.csv'))
    md = markdown(mean, sd, cols, headers, best, n)
    with open(os.path.join(root, 'table.md'), 'w') as f:
        f.write(f'Accuracy (%): static merges, SMILE, WEMoE, E-WEMoE and MINGLE with {ROUTE_TEXT[a.static_route]}, '
                f'FREE-Merging, MoW and Ours with '
                f'{ROUTE_TEXT["gate"]}; Fairness (FairMerging F(D), mean over tasks); {a.model}, mean ± sd over seeds '
                f'{a.seeds}.\n\n{md}\n')
    with open(os.path.join(root, 'table.tex'), 'w') as f:
        f.write(latex(mean, sd, cols, a.tasks, best))
    figure(mean, sd, cols, headers, best, os.path.join(root, 'table.png'), f'Accuracy (%) — {a.model}')

    tcols = [f'true_{t}' for t in a.tasks] + ['AvgTrue']
    tmean, tsd, tn = aggregate(df, tcols)
    tbest = ranks(tmean, tcols)
    lines = ['| Method | ' + ' | '.join(a.tasks) + ' | Avg |', '|---' * (len(tcols) + 1) + '|']
    for method in ['individual'] + methods:
        if method in tmean.index:
            lines.append(f'| {method} | ' + ' | '.join(cell(tmean, tsd, method, c, tbest, '.2f', 'md') for c in tcols) + ' |')
    with open(os.path.join(root, 'table_true_head.md'), 'w') as f:
        f.write('Sanity check: accuracy (%) with the true task\'s head (no routing).\n\n' + '\n'.join(lines) + '\n')
    print(md)
    missing = [m for m in methods if m not in mean.index]
    if missing:
        print(f'\nmissing: {missing}')


if __name__ == '__main__':
    main()
