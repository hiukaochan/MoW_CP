"""Algorithm A (or A2 with --gate-algo A2): fit and freeze the predictor.  Only D_fit is read here.

python src/main_fit.py --model ViT-B-32 --run my_run
python src/main_fit.py --model ViT-B-32 --gate-algo A2 --tau 2 --run my_run_a2

Split the pooled test sets (Eq. 8), train the gate on D_fit, choose the dynamic layers, statically
merge the rest, check the per-sample merge against the explicit one, and save everything that
main_forward.py and main_conformal.py need to <out-root>/<run>/.
"""
import argparse
import copy
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import TrivialAugmentWide
from tqdm import tqdm

import config
import static_merge
from conformal import eps_lower_bound
from dynamic import DynamicEncoder, select_dynamic_params, self_check
from gating import GatingNet, train_gate, train_gate_unc
from heads import get_classification_head
from splits import CAL, CAL_RULES, FIT, TEST, PooledDataset, make_split


def parse():
    ap = config.add_common_args(argparse.ArgumentParser())
    ap.add_argument('--model', default='ViT-L-14', help='ViT-L-14 or ViT-B-32')
    ap.add_argument('--tasks', type=lambda s: s.split(','), default=config.TASKS)
    ap.add_argument('--seed', type=int, default=0, help='seeds the split, the gate fit and the static-merge fit')
    ap.add_argument('--cal-rule', default='half', choices=CAL_RULES,
                    help='half: n_k = floor((N_k - |U_k|) / 2) (pilot); eq8: Eq. (8)')
    ap.add_argument('--limit-per-task', type=int, default=None, help='subsample each task (smoke runs)')
    ap.add_argument('--m', type=int, default=5, help='number of dynamic attention / MLP blocks')
    ap.add_argument('--alpha', type=float, default=0.1, help='target miscoverage; fixes eps when --eps auto, and the A2 quantile level')
    ap.add_argument('--eps', default='auto', help="gate smoothing in (0, 1], or 'auto' for the bound of Eq. (4)")
    ap.add_argument('--gating-epochs', type=int, default=5)
    ap.add_argument('--gating-lr', type=float, default=1e-4)
    ap.add_argument('--gate-algo', default='A', choices=['A', 'A2'],
                    help='A: cross-entropy only; A2: cross-entropy + lambda_unc * soft conformal quantile')
    ap.add_argument('--lambda-unc', type=float, default=1.0, help='A2: uncertainty coefficient lambda_unc >= 0')
    ap.add_argument('--quantile-h', type=float, default=0.01, help='A2: SoftWQ smoothing h > 0')
    ap.add_argument('--tau', type=int, default=1, help='A2: randomization parameter used in training')
    ap.add_argument('--gate-per-task', type=int, default=16, help='A2: minibatch size |I_k| per task (>= 2)')
    ap.add_argument('--n-anchors', type=int, default=None, help='A2: anchors |R_k| per task (default: all of I_k)')
    ap.add_argument('--gate-ckpt', default=None,
                    help='load the gate from this file if it exists, else train it and save it there')
    ap.add_argument('--gate-only', action='store_true', help='stop after the gate (requires --gate-ckpt)')
    ap.add_argument('--static', default='adamergingpp', choices=static_merge.METHODS)
    ap.add_argument('--scaling-coef', type=float, default=0.3, help='task_arithmetic / ties')
    ap.add_argument('--ties-k', type=float, default=20, help='TIES: percentage of entries kept')
    ap.add_argument('--adamerging-steps', type=int, default=500)
    ap.add_argument('--adamerging-batch-size', type=int, default=16)
    ap.add_argument('--merge-device', default='cpu', help='where AdaMerging keeps the K+1 parameter copies')
    ap.add_argument('--static-ckpt', default=None, help='authors_ckpt: path to lw_adamergingpp.pth')
    ap.add_argument('--static-from', default=None,
                    help='predictor.pt of an earlier run with the same split and --static: reuse its static merge')
    ap.add_argument('--skip-self-check', action='store_true')
    return ap.parse_args()


def main():
    a = parse()
    out = config.run_dir(a)
    log = config.create_log(out, 'log_fit.txt')
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)  # also seeds CUDA
    K = len(a.tasks)

    assert not a.gate_only or a.gate_ckpt, '--gate-only needs --gate-ckpt'
    encoder = config.load_pretrained_encoder(a.ckpt_root, a.model)
    ptm = encoder.state_dict()

    # ---- data: D_fit / D_cal / D_test over the pooled test sets (Eq. 8)
    pps = copy.deepcopy(encoder.val_preprocess)  # Data Augmentation for the gate, as in MoW
    pps.transforms.insert(0, TrivialAugmentWide())
    dss = config.load_test_datasets(a.tasks, encoder.val_preprocess, a)
    dss_aug = config.load_test_datasets(a.tasks, pps, a)
    split = make_split([len(ds) for ds in dss], a.seed, a.limit_per_task, a.cal_rule)
    task, local, role = split['task'], split['local'], split['role']
    sizes = {r: [int(((role == c) & (task == k)).sum()) for k in range(K)]
             for r, c in [('fit', FIT), ('cal', CAL), ('test', TEST)]}
    log.info(f'split sizes per task: {sizes}; min_k n_k = {min(sizes["cal"])}')

    if a.eps == 'auto':
        eps = eps_lower_bound(K, a.alpha, min(sizes['cal']))
        if eps > 1:
            log.warning(f'Eq. (4) is infeasible (lower bound {eps:.3f} > 1); using eps = 1')
            eps = 1.0
    else:
        eps = float(a.eps)
    log.info(f'eps = {eps:.6f}')

    # ---- gate (Alg. A lines 1-3, or Alg. A2 lines 1-28)
    fit = role == FIT
    if a.gate_ckpt and os.path.exists(a.gate_ckpt):
        saved = torch.load(a.gate_ckpt, map_location='cpu', weights_only=False)
        assert saved['tasks'] == a.tasks and saved['seed'] == a.seed and saved['gate_algo'] == a.gate_algo, \
            f'{a.gate_ckpt} was trained for another configuration'
        assert np.array_equal(saved['fit_rows'], np.flatnonzero(fit)), f'{a.gate_ckpt}: D_fit differs'
        gate = GatingNet(num_task=K, config=saved['gate_config'])
        gate.load_state_dict(saved['gate_state'])
        gate.eval().requires_grad_(False)
        log.info(f'gate: loaded from {a.gate_ckpt}')
    else:
        gate = GatingNet(num_task=K)
        fit_ds = PooledDataset(dss_aug, task[fit], local[fit])
        if a.gate_algo == 'A2':
            log.info(f'gate: Alg. A2, lambda_unc = {a.lambda_unc}, h = {a.quantile_h}, tau = {a.tau}, '
                     f'alpha = {a.alpha}, {a.gate_per_task} per task, anchors {a.n_anchors or "all"}')
            train_gate_unc(gate, fit_ds, task[fit], K, a.alpha, a.tau, eps, a.lambda_unc, a.quantile_h,
                           a.gating_epochs, a.gate_per_task, a.gating_lr, a.device, a.num_workers,
                           a.n_anchors, a.seed, log)
        else:
            train_gate(gate, fit_ds, a.gating_epochs, a.batch_size, a.gating_lr, a.device, a.num_workers, log)
        if a.gate_ckpt:
            os.makedirs(os.path.dirname(os.path.abspath(a.gate_ckpt)), exist_ok=True)
            torch.save(dict(tasks=a.tasks, seed=a.seed, gate_algo=a.gate_algo, eps=eps, tau=a.tau,
                            lambda_unc=a.lambda_unc, fit_rows=np.flatnonzero(fit),
                            gate_state={k: v.cpu() for k, v in gate.state_dict().items()},
                            gate_config=gate.model.config.to_dict()), a.gate_ckpt)
            log.info(f'gate: saved to {a.gate_ckpt}')
    gate.cpu()
    if a.gate_only:
        return
    fts = [config.load_finetuned_state_dict(a.ckpt_root, a.model, t)
           for t in tqdm(a.tasks, desc='Loading checkpoints')]

    # ---- dynamic layers (lines 5-12)
    dyn_params, dyn_info = select_dynamic_params(fts, a.m, a.model)
    log.info(f"dynamic attention blocks {dyn_info['attn_blocks']}, MLP blocks {dyn_info['mlp_blocks']}, "
             f"also {dyn_info['visual_extra']}; {len(dyn_params)} dynamic tensors")

    # ---- static merge (lines 13-15)
    log.info(f'static merge: {a.static}')
    reused = None
    if a.static_from and os.path.exists(a.static_from):
        prev = torch.load(a.static_from, map_location='cpu', weights_only=False)
        prev_cfg = config.load_json(os.path.join(os.path.dirname(a.static_from), 'config.json'))
        if (np.array_equal(prev['split']['role'], role) and prev['tasks'] == a.tasks
                and prev_cfg.get('static') == a.static and prev['model'] == a.model):
            reused = prev['static_state']
            log.info(f'static merge: reused from {a.static_from}')
        else:
            log.warning(f'{a.static_from} has another split or static merge; refitting')
    if reused is not None:
        merged = reused
    elif a.static == 'weight_average':
        merged = static_merge.weight_average(ptm, fts)
    elif a.static == 'task_arithmetic':
        merged = static_merge.task_arithmetic(ptm, fts, a.scaling_coef)
    elif a.static == 'ties':
        merged = static_merge.ties(ptm, fts, a.scaling_coef, a.ties_k)
    elif a.static in static_merge.DATA_DEPENDENT:
        tvs = static_merge.task_vectors(ptm, fts, ties_trim=a.static == 'adamergingpp', K=a.ties_k)
        fts.clear()  # not needed after this: frees K fine-tuned copies (~11 GB for ViT-L-14) before AdaMerging
        mow = config.mow_args(a.model, a.ckpt_root, a.data_location, a.device)
        heads = [get_classification_head(mow, t) for t in a.tasks]
        loaders = [DataLoader(PooledDataset(dss, task[fit & (task == k)], local[fit & (task == k)]),
                              batch_size=a.adamerging_batch_size, shuffle=True,
                              num_workers=a.num_workers if a.fit_workers is None else a.fit_workers)
                   for k in range(K)]
        merged = static_merge.adamerging(copy.deepcopy(encoder), ptm, tvs, heads, loaders,
                                         steps=a.adamerging_steps, device=a.device,
                                         merge_device=a.merge_device, log=log)
    else:
        path = a.static_ckpt or os.path.join(a.ckpt_root, a.model, 'lw_adamergingpp.pth')
        log.warning(f'{path} was fitted on the full test sets, which include D_cal and D_test: '
                    'Assumption 1 fails and the coverage guarantee does not formally hold for this run.')
        merged = static_merge.authors_ckpt(encoder, path)
    encoder.load_state_dict(merged)

    # ---- the per-sample merge must reproduce the explicit one
    err = None
    if not a.skip_self_check:
        err = self_check(DynamicEncoder(encoder, dyn_params), encoder, dyn_params, a.device)
        log.info(f'self-check: max relative gap to the explicit merge = {err:.2e}')
        assert err < 1e-3, 'per-sample dynamic encoder disagrees with the explicit merge'

    # ---- freeze (lines 19-20)
    torch.save(dict(model=a.model, tasks=a.tasks, gate_state=gate.state_dict(),
                    gate_config=gate.model.config.to_dict(),
                    static_state={k: v.cpu() for k, v in encoder.state_dict().items()},
                    dyn_names=list(dyn_params), split=split), os.path.join(out, 'predictor.pt'))
    np.savez(os.path.join(out, 'split.npz'), **split)
    config.save_json(os.path.join(out, 'config.json'),
                     dict(vars(a), K=K, eps=eps, sizes=sizes, dynamic=dyn_info, self_check=err))
    log.info(f'saved the frozen predictor to {out}')


if __name__ == '__main__':
    main()
