"""Fit one baseline on D_fit and score it on D_test, for the comparison table.

python src/main_baseline.py --model ViT-B-32 --seed 0 --method task_arithmetic

The split is `splits.make_split` with the same seed, rule and limit as main_fit.py, so every method
sees the D_fit / D_test of the MoW run of that seed.  The head of each test image is picked by a gate of
the seed (`--gate-ckpt`, written by `main_fit.py --gate-only`): the plain cross-entropy gate (Alg. A) for every
method, FREE-Merging included (its router picks the expert too).  `--gate-algo A2` is for ablations only: A2 is
the conformally trained gate of our method.  Writes
<out-root>/<model>/<method>/s<seed>/{scores.npz, metrics.json, log.txt}.  Settings are those of each
method's official code (see README, "Baselines").

`individual` runs every fine-tuned model on its own task's test images with its own head: the
fairness reference (and a sanity row), not a merging method.
"""
import argparse
import copy
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

import config
import evaluate
import static_merge
from gating import GatingNet
from heads import get_classification_head
from splits import CAL_RULES, FIT, TEST, PooledDataset, make_split

METHODS = ['individual', 'weight_average', 'task_arithmetic', 'ties', 'fisher', 'regmean', 'mtl', 'adamerging',
           'adamergingpp', 'wemoe', 'ewemoe', 'smile', 'mingle', 'free']


def parse(argv=None):
    ap = config.add_common_args(argparse.ArgumentParser())
    ap.add_argument('--model', default='ViT-B-32')
    ap.add_argument('--tasks', type=lambda s: s.split(','), default=config.TASKS)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--method', required=True, choices=METHODS)
    ap.add_argument('--cal-rule', default='half', choices=CAL_RULES)
    ap.add_argument('--limit-per-task', type=int, default=None)
    ap.add_argument('--gate-algo', default=None, choices=['A', 'A2'],
                    help='gate that routes the test images (default A; A2 is our conformally trained gate, ablation only)')
    ap.add_argument('--gate-ckpt', default=None, help='default: <out-root>/<model>/gates/s<seed>_<gate-algo>.pt')
    ap.add_argument('--out', default=None, help='default: <out-root>/<model>/<method>/s<seed>')
    ap.add_argument('--eval-batch-size', type=int, default=64)
    # Task Arithmetic / TIES (task_vectors, ties-merging, as in static_merge.py)
    ap.add_argument('--scaling-coef', type=float, default=0.3)
    ap.add_argument('--ties-k', type=float, default=20)
    # AdaMerging(++) (AdaMerging repository, as in static_merge.py)
    ap.add_argument('--adamerging-steps', type=int, default=500)
    ap.add_argument('--adamerging-batch-size', type=int, default=16)
    ap.add_argument('--merge-device', default='cpu')
    ap.add_argument('--reuse-static', default='auto',
                    help="adamergingpp: a MoW predictor.pt of the same seed to take the AdaMerging++ merge from; "
                         "'auto' = <out-root>/<model>/mow_m5_s<seed>/predictor.pt if present; 'none' refits")
    # Fisher Merging, RegMean (FusionBench clip_fisher_merging.yaml, clip_regmean.yaml)
    ap.add_argument('--fisher-examples', type=int, default=256)
    ap.add_argument('--regmean-examples', type=int, default=256)
    ap.add_argument('--regmean-ratio', type=float, default=0.95, help='reduce_non_diagonal_ratio')
    ap.add_argument('--stat-batch-size', type=int, default=32)
    # Traditional MTL (task_vectors finetune.py)
    ap.add_argument('--mtl-steps', type=int, default=2000)
    ap.add_argument('--mtl-batch-size', type=int, default=128)
    ap.add_argument('--mtl-micro-batch', type=int, default=32)
    ap.add_argument('--mtl-lr', type=float, default=1e-5)
    ap.add_argument('--mtl-wd', type=float, default=0.1)
    ap.add_argument('--mtl-warmup', type=int, default=500)
    # WEMoE / E-WEMoE (FusionBench weight_ensembling_moe.yaml, sparse_weight_ensembling_moe.yaml)
    ap.add_argument('--wemoe-steps', type=int, default=1000)
    ap.add_argument('--wemoe-lr', type=float, default=1e-4)
    ap.add_argument('--wemoe-batch-size', type=int, default=16)
    ap.add_argument('--wemoe-init-lambda', type=float, default=0.3)
    ap.add_argument('--ewemoe-prune-ratio', type=float, default=0.9)
    # SMILE (FusionBench examples/smile_upscaling/clip-vit-base-patch32.sh)
    # FusionBench's default config (config/method/smile_upscaling/smile_upscaling.yaml: gate_k 1, k 128); the SMILE
    # paper's ViT-B/32 rows use (16, 32) and (16, 128)
    ap.add_argument('--smile-gate-k', type=int, default=1)
    ap.add_argument('--smile-k', type=int, default=128)
    ap.add_argument('--smile-top-k', type=int, default=1)
    # MINGLE (official config/method/mingle/mingle.yaml)
    ap.add_argument('--mingle-rank', type=int, default=64)
    ap.add_argument('--mingle-steps', type=int, default=50)
    ap.add_argument('--mingle-lr', type=float, default=1e-4)
    ap.add_argument('--mingle-batch-size', type=int, default=16)
    ap.add_argument('--mingle-per-class', type=int, default=5)
    ap.add_argument('--mingle-subspace-k', type=int, default=3)
    ap.add_argument('--mingle-gamma', type=float, default=1.0)
    ap.add_argument('--mingle-beta', type=float, default=0.99)
    # FREE-Merging (official merge_vit/config/ViT-B-32_8_FREE.yaml)
    ap.add_argument('--free-filter-ratio', type=float, default=0.7)
    ap.add_argument('--free-top-k-keep', type=float, default=0.01)
    ap.add_argument('--free-scaling-coef', type=float, default=0.5)
    return ap.parse_args(argv)


def loader(ds, rows_task, rows_local, batch_size, shuffle, a, seed=0, drop_last=False, per_task=False):
    gen = torch.Generator().manual_seed(seed)
    workers = a.fit_workers if per_task and a.fit_workers is not None else a.num_workers
    return DataLoader(PooledDataset(ds, rows_task, rows_local), batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, generator=gen if shuffle else None, drop_last=drop_last)


def fit_loaders(dss, task, local, fit, K, batch_size, a):
    """One shuffled loader per task over U_k (D_fit of task k)."""
    return [loader(dss, task[fit & (task == k)], local[fit & (task == k)], batch_size, True, a, seed=a.seed * 100 + k,
                   per_task=True) for k in range(K)]


@torch.no_grad()
def gate_probs(a, dss, task, local, fit, test, K, log):
    """p(x) of the seed's cross-entropy gate on the D_test rows (cached next to the gate)."""
    path = a.gate_ckpt
    cache = path[:-3] + '_test.npz'
    rows = np.flatnonzero(test)
    if os.path.exists(cache):
        z = np.load(cache)
        if np.array_equal(z['rows'], rows):
            return z['p']
    assert os.path.exists(path), f'{path} is missing: run main_fit.py --gate-only --gate-ckpt {path} first'
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['tasks'] == a.tasks and saved['seed'] == a.seed and saved['gate_algo'] == a.gate_algo, \
        f"{path}: gate {saved['gate_algo']} of seed {saved['seed']}, expected {a.gate_algo} of seed {a.seed}"
    assert np.array_equal(saved['fit_rows'], np.flatnonzero(fit)), f'{path}: D_fit differs from this split'
    gate = GatingNet(num_task=K, config=saved['gate_config'])
    gate.load_state_dict(saved['gate_state'])
    gate.to(a.device).eval()
    P = []
    for x, _, _ in tqdm(loader(dss, task[test], local[test], a.eval_batch_size, False, a), desc='Gate'):
        P.append(gate.probs(x.to(a.device)).float().cpu().numpy())
    P = np.concatenate(P)
    np.savez(cache, rows=rows, p=P)
    log.info(f'gate accuracy on D_test: {(P.argmax(1) == task[test]).mean():.4f}')
    return P


def static_features(encoder, state, device):
    enc = copy.deepcopy(encoder)
    enc.load_state_dict(state)
    enc.to(device).eval()
    return lambda x, p: enc(x)


def main(argv=None):
    a = parse(argv)
    a.gate_algo = a.gate_algo or 'A'
    a.gate_ckpt = a.gate_ckpt or os.path.join(a.out_root, a.model, 'gates', f's{a.seed}_{a.gate_algo}.pt')
    out = a.out or os.path.join(a.out_root, a.model, a.method, f's{a.seed}')
    os.makedirs(out, exist_ok=True)
    log = config.create_log(out, 'log.txt')
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    K, dev, t0 = len(a.tasks), a.device, time.time()
    log.info(f'{a.method} on {a.model}, seed {a.seed}')

    encoder = config.load_pretrained_encoder(a.ckpt_root, a.model)
    dss = config.load_test_datasets(a.tasks, encoder.val_preprocess, a)
    split = make_split([len(ds) for ds in dss], a.seed, a.limit_per_task, a.cal_rule)
    task, local, role = split['task'], split['local'], split['role']
    fit, test = role == FIT, role == TEST
    mow = config.mow_args(a.model, a.ckpt_root, a.data_location, a.device)
    heads = [get_classification_head(mow, t) for t in a.tasks]
    test_loader = loader(dss, task[test], local[test], a.eval_batch_size, False, a)

    if a.method == 'individual':
        parts = []
        for k, t in enumerate(a.tasks):
            enc = config.load_pretrained_encoder(a.ckpt_root, a.model)
            enc.load_state_dict(config.load_finetuned_state_dict(a.ckpt_root, a.model, t))
            enc.to(dev).eval()
            sel = test & (task == k)
            onehot = np.eye(K, dtype=np.float32)[np.full(int(sel.sum()), k)]  # route = own task
            parts.append(evaluate.run(lambda x, p: enc(x), heads, loader(dss, task[sel], local[sel],
                                      a.eval_batch_size, False, a), onehot, dev, desc=f'Individual {t}'))
            del enc
        scores = evaluate.concat(parts)
        metrics = evaluate.save(out, scores, a.tasks, dict(method=a.method, seed=a.seed, model=a.model,
                                                           seconds=time.time() - t0))
        log.info(f"individual: avg true-head accuracy {metrics['Avg']['acc_true']:.2f}")
        return

    P = gate_probs(a, dss, task, local, fit, test, K, log)
    ptm = encoder.state_dict()
    fts = [config.load_finetuned_state_dict(a.ckpt_root, a.model, t) for t in tqdm(a.tasks, desc='Loading checkpoints')]
    extra = {}

    m = a.method
    if m == 'weight_average':
        features = static_features(encoder, static_merge.weight_average(ptm, fts), dev)
    elif m == 'task_arithmetic':
        features = static_features(encoder, static_merge.task_arithmetic(ptm, fts, a.scaling_coef), dev)
    elif m == 'ties':
        features = static_features(encoder, static_merge.ties(ptm, fts, a.scaling_coef, a.ties_k), dev)
    elif m in ('adamerging', 'adamergingpp'):
        reuse = a.reuse_static
        if reuse == 'auto':
            reuse = os.path.join(a.out_root, a.model, f'mow_m5_s{a.seed}', 'predictor.pt')
        state = None
        if m == 'adamergingpp' and reuse != 'none' and os.path.exists(reuse):
            pred = torch.load(reuse, map_location='cpu', weights_only=False)
            if np.array_equal(pred['split']['role'], role) and pred['tasks'] == a.tasks:
                state, extra['reused_static'] = pred['static_state'], reuse
                log.info(f'adamergingpp: reusing the AdaMerging++ merge of {reuse}')
        if state is None:
            tvs = static_merge.task_vectors(ptm, fts, ties_trim=m == 'adamergingpp', K=a.ties_k)
            fts.clear()  # not needed after this: frees K fine-tuned copies (~11 GB for ViT-L-14)
            lds = fit_loaders(dss, task, local, fit, K, a.adamerging_batch_size, a)
            state = static_merge.adamerging(copy.deepcopy(encoder), ptm, tvs, heads, lds, steps=a.adamerging_steps,
                                            device=dev, merge_device=a.merge_device, log=log)
        features = static_features(encoder, state, dev)
    elif m == 'fisher':
        from baselines.static import fisher_merge
        lds = fit_loaders(dss, task, local, fit, K, a.stat_batch_size, a)
        features = static_features(encoder, fisher_merge(encoder, fts, heads, lds, a.fisher_examples,
                                                         device=dev, log=log), dev)
    elif m == 'regmean':
        from baselines.static import regmean_merge
        lds = fit_loaders(dss, task, local, fit, K, a.stat_batch_size, a)
        features = static_features(encoder, regmean_merge(encoder, fts, lds, a.regmean_examples, a.regmean_ratio,
                                                          device=dev, log=log), dev)
    elif m == 'mtl':
        from baselines.static import mtl_finetune
        dss_train = config.load_test_datasets(a.tasks, encoder.train_preprocess, a)
        ld = loader(dss_train, task[fit], local[fit], a.mtl_micro_batch, True, a, seed=a.seed, drop_last=True)
        state = mtl_finetune(encoder, heads, ld, a.mtl_steps, a.mtl_batch_size, a.mtl_lr, a.mtl_wd, a.mtl_warmup,
                             device=dev, log=log)
        features = static_features(encoder, state, dev)
    elif m in ('wemoe', 'ewemoe'):
        from baselines import wemoe
        sparse = m == 'ewemoe'
        enc = wemoe.build(encoder, fts, a.wemoe_init_lambda, shared_gate=sparse,
                          prune_ratio=a.ewemoe_prune_ratio if sparse else 0.0)
        lds = fit_loaders(dss, task, local, fit, K, a.wemoe_batch_size, a)
        enc = wemoe.test_time_adaptation(enc, heads, lds, a.wemoe_steps, a.wemoe_lr, dev, log)
        features = lambda x, p: enc(x)
    elif m == 'smile':
        from baselines import smile
        enc = smile.build(encoder, fts, a.smile_gate_k, a.smile_k, a.smile_top_k, device=dev).to(dev)
        features = lambda x, p: enc(x)
    elif m == 'mingle':
        from baselines import mingle
        rng = random.Random(a.seed)
        fit_rows = np.flatnonzero(fit)
        seed_loaders = []
        for k in range(K):  # a few samples per class of U_k (labels only stratify the draw)
            rows_k = fit_rows[task[fit_rows] == k]
            pick = mingle.seed_subset(_labels(dss[k], local[rows_k]), a.mingle_per_class, rng)
            sel = rows_k[np.array(sorted(pick))]
            seed_loaders.append(loader(dss, task[sel], local[sel], a.mingle_batch_size, True, a, seed=a.seed * 100 + k,
                                       per_task=True))
        order = mingle.task_order(K, a.seed)
        extra['order'] = [a.tasks[k] for k in order]
        log.info(f'mingle: task order {extra["order"]}')
        enc = mingle.run(encoder, fts, heads, seed_loaders, order, a.mingle_rank, a.mingle_steps, a.mingle_lr,
                         a.mingle_subspace_k, a.mingle_gamma, a.mingle_beta, dev, log)
        features = lambda x, p: enc(x)
    elif m == 'free':
        from baselines.free import FreeMerging
        model = FreeMerging(encoder, fts, a.free_filter_ratio, a.free_top_k_keep, a.free_scaling_coef).to(dev)
        extra['rescaling'] = [float(r) for r in model.rescaling]
        features = model
    else:
        raise ValueError(m)

    fit_seconds = time.time() - t0
    del fts
    scores = evaluate.run(features, heads, test_loader, P, dev, desc=f'Eval {m}')
    metrics = evaluate.save(out, scores, a.tasks, dict(method=m, seed=a.seed, model=a.model, fit_seconds=fit_seconds,
                                                       seconds=time.time() - t0, gate_algo=a.gate_algo, args=vars(a),
                                                       **extra))
    log.info(f"{m}: avg accuracy {metrics['Avg']['acc']:.2f} (gate head), {metrics['Avg']['acc_true']:.2f} (true head)")


def _labels(ds, local):
    """Labels of rows `local` of one task dataset, without decoding images when possible."""
    for attr in ('labels', 'targets'):
        if hasattr(ds, attr):
            return [int(np.asarray(getattr(ds, attr))[i]) for i in local]
    return [int(ds[int(i)][1]) for i in local]


if __name__ == '__main__':
    main()
