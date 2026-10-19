"""Network passes of Algorithms B and C: run the frozen predictor once over D_cal and D_test.

python src/main_forward.py --run my_run

For every sample this caches the gate p(x) and the probabilities q_k(. | x) of all K heads on the
input-dependent merged backbone, so that main_conformal.py needs no network.
"""
import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dynamic import DynamicEncoder
from gating import GatingNet
from heads import get_classification_head
from splits import FIT, PooledDataset


def main():
    a = config.add_common_args(argparse.ArgumentParser()).parse_args()
    out = config.run_dir(a)
    log = config.create_log(out, 'log_forward.txt')
    pred = torch.load(os.path.join(out, 'predictor.pt'), map_location='cpu', weights_only=False)
    model, tasks, K = pred['model'], pred['tasks'], len(pred['tasks'])

    encoder = config.load_pretrained_encoder(a.ckpt_root, model)
    encoder.load_state_dict(pred['static_state'])
    dyn_params = {n: [] for n in pred['dyn_names']}
    for t in tqdm(tasks, desc='Loading dynamic weights'):  # one checkpoint in memory at a time
        ft = config.load_finetuned_state_dict(a.ckpt_root, model, t)
        for n in dyn_params:
            dyn_params[n].append(ft[n].clone())
        del ft
    preprocess = encoder.val_preprocess
    merged_encoder = DynamicEncoder(encoder, dyn_params).to(a.device).eval()
    del dyn_params

    gate = GatingNet(num_task=K, config=pred['gate_config'])
    gate.load_state_dict(pred['gate_state'])
    gate.to(a.device).eval()
    mow = config.mow_args(model, a.ckpt_root, a.data_location, a.device)
    heads = [get_classification_head(mow, t).to(a.device) for t in tasks]
    offsets = np.concatenate([[0], np.cumsum([h.weight.shape[0] for h in heads])])

    split = pred['split']
    keep = split['role'] != FIT
    dss = config.load_test_datasets(tasks, preprocess, a)
    loader = DataLoader(PooledDataset(dss, split['task'][keep], split['local'][keep]),
                        batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers)
    P, Q, T, Y = [], [], [], []
    with torch.no_grad():
        for x, k, y in tqdm(loader, desc='Forward'):
            x = x.to(a.device)
            p = gate.probs(x)                       # one gate vector per sample (Note 2)
            h = merged_encoder(x, p)                # h_M(x), Eq. (5)
            q = torch.cat([head(h).softmax(dim=1) for head in heads], dim=1)  # Eq. (6)
            P.append(p.float().cpu().numpy())
            Q.append(q.float().cpu().numpy())
            T.append(k.numpy())
            Y.append(y.numpy())
    P, Q, T, Y = np.concatenate(P), np.concatenate(Q), np.concatenate(T), np.concatenate(Y)
    assert (Y < np.diff(offsets)[T]).all(), 'a label is outside its task head'
    np.savez(os.path.join(out, 'cache.npz'), task=T, label=Y, role=split['role'][keep], p=P, q=Q,
             offsets=offsets, tasks=np.array(tasks))
    log.info(f'cached {len(T)} samples, {offsets[-1]} global classes; gate accuracy {(P.argmax(1) == T).mean():.4f}')


if __name__ == '__main__':
    main()
