"""Gating network G : X -> R^K and its training on D_fit (spec Alg. A, lines 1-3, and Alg. A2, lines 1-28).

Differs from Mixture_of_Weights' Gating_Net in one way: the head returns logits, and
p(x) = softmax(G(x)) is applied once.  The original appends a Softmax layer to the head and then
trains with CrossEntropyLoss on top of it.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import MobileNetV2Config, MobileNetV2ForImageClassification

BASE_CKPT = 'google/mobilenet_v2_1.0_224'


class GatingNet(nn.Module):  # Input size: 3, 224, 224
    def __init__(self, num_task, base_ckpt=BASE_CKPT, config=None):
        """`config` (a dict) rebuilds the architecture without downloading the base weights."""
        super().__init__()
        if config is None:
            self.model = MobileNetV2ForImageClassification.from_pretrained(base_ckpt)
        else:
            self.model = MobileNetV2ForImageClassification(MobileNetV2Config.from_dict(config))
        self.model.classifier = nn.Linear(self.model.classifier.in_features, num_task)
        self.num_task = num_task

    def forward(self, x):
        """G(x): task logits, one row per sample."""
        return self.model(x).logits

    def probs(self, x):
        """p(x) = softmax(G(x)), computed independently for each sample.  Eq. (2)."""
        return self.forward(x).softmax(dim=1)


def train_gate(gate, ds, epochs=5, batch_size=32, lr=1e-4, device='cpu', num_workers=0, log=None):
    """Minimise the task-classification cross-entropy on D_fit; `ds` yields (image, task, label)."""
    gate.to(device)
    optimizer = torch.optim.Adam(gate.parameters(), lr=lr)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    for epoch in range(epochs):
        gate.train()
        loss_sum, correct, n = 0., 0, 0
        for x, k, _ in tqdm(loader, desc=f'Training Gating {epoch + 1}/{epochs}'):
            x, k = x.to(device), k.to(device)
            logits = gate(x)
            loss = F.cross_entropy(logits, k)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(k)
            correct += (logits.argmax(dim=1) == k).sum().item()
            n += len(k)
        if log is not None:
            log.info(f'gate epoch {epoch + 1}: loss {loss_sum / n:.4f}, train acc {correct / n:.4f}')
    gate.eval()
    for p in gate.parameters():
        p.requires_grad = False
    return gate


# ---------------------------------------------------------------------------------------------
# Algorithm A2: uncertainty-aware training, L_gate = L_CE + lambda_unc L_unc


def soft_weighted_quantile(s, w, alpha, h, iters=60):
    """SoftWQ_{1-alpha,h}: the root t of F_h(t) = sum_j w_j sigmoid((t - s_j) / h) = 1 - alpha.  Def. 1.

    Row-wise over the last axis of `s` and `w` (weights summing to 1 per row).  The root is found by
    bisection without autograd; the gradient is the implicit-function one,
    dQ / ds_j = w_j sigmoid'_j / sum_r w_r sigmoid'_r, through one Newton step whose denominator is
    detached (its value is the root itself).  The caller detaches `w` when it is sg(w) (Def. 2).
    """
    target = 1 - alpha
    c = abs(math.log(target / alpha)) + 10  # sigmoid(-c) < 1 - alpha < sigmoid(c): the root is inside
    with torch.no_grad():
        sd, wd = s.detach(), w.detach()
        lo, hi = sd.min(-1).values - c * h, sd.max(-1).values + c * h
        for _ in range(iters):  # F_h is strictly increasing in t
            mid = (lo + hi) / 2
            below = (wd * torch.sigmoid((mid.unsqueeze(-1) - sd) / h)).sum(-1) < target
            lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
        t = (lo + hi) / 2
    sig = torch.sigmoid((t.unsqueeze(-1) - s) / h)
    F_t = (w * sig).sum(-1)
    dF_t = ((w * sig * (1 - sig)).sum(-1) / h).detach().clamp_min(torch.finfo(s.dtype).tiny)
    return t - (F_t - target) / dF_t


def uncertainty_loss(p, task, K, tau, eps, alpha, h, n_anchors=None, draws=None):
    """L_unc of Alg. A2, lines 9-24, for one minibatch.

    `p` (B, K): p_theta(x_j), with autograd; `task` (B,): the task of each row, every task with at
    least 2 rows.  For each task k and anchor i in R_k (all of I_k, or `n_anchors` drawn at random):
    L_i ~ Multinomial(tau, p_theta,eps(x_i)); weights w_j ~ exp(sum_a L_i,a log p_theta,eps,a(x_j))
    over I_k, anchor included, then sg; Q_{k,L_i} = SoftWQ of the scores 1 - p_theta,k(x_j), j != i,
    plus score 1 for the anchor.  L_unc = sum_k mean_{i in R_k} Q_{k,L_i} / K.

    `draws` (from an earlier call) reuses the anchors and counts.  Returns (L_unc, draws), where
    draws[k] = (anchor positions within I_k, counts L (|R_k|, K)).
    """
    p_eps = (1 - eps) * p + eps / K  # Eq. (3); line 7
    loss, out = p.new_zeros(()), []
    for k in range(K):
        idx = torch.nonzero(task == k).flatten()
        n = len(idx)
        assert n >= 2, f'task {k} has {n} rows in the minibatch; Alg. A2 needs |I_k| >= 2'
        log_pe = p_eps[idx].log()
        if draws is None:
            with torch.no_grad():
                anc = (torch.arange(n, device=p.device) if n_anchors is None or n_anchors >= n
                       else torch.randperm(n, device=p.device)[:n_anchors])                       # line 11
                picks = torch.multinomial(p_eps[idx][anc].detach(), tau, replacement=True)        # line 13
                L = nn.functional.one_hot(picks, K).sum(1).to(p.dtype)
        else:
            anc, L = draws[k]
        out.append((anc, L))
        w = (L @ log_pe.T).softmax(dim=1).detach()        # lines 15, 17, 20, then sg; (R_k, |I_k|)
        s = (1 - p[idx, k]).unsqueeze(0).expand(len(anc), n)  # line 18: s^gate_j = 1 - p_theta,k(x_j)
        own = nn.functional.one_hot(anc, n).bool()            # line 14: J_k,i = I_k minus {i} ...
        s = torch.where(own, torch.ones_like(s), s)           # ... and the anchor enters with score 1
        loss = loss + soft_weighted_quantile(s, w, alpha, h).sum() / (K * len(anc))  # lines 21, 23
    return loss, out


class StratifiedBatchSampler(torch.utils.data.Sampler):
    """Batches of `per_task` distinct positions from every task (Alg. A2, line 4: B_k from each U_k).

    Each task is reshuffled on its own once fewer than `per_task` unused positions are left, so small
    tasks are revisited more often.  `steps` batches per pass (one epoch)."""

    def __init__(self, task_ids, per_task, steps, seed=0):
        task_ids = np.asarray(task_ids)
        self.groups = [np.flatnonzero(task_ids == k) for k in np.unique(task_ids)]
        self.sizes = [min(per_task, len(g)) for g in self.groups]
        assert min(self.sizes) >= 2, 'Alg. A2 needs at least 2 samples per task in every minibatch'
        self.steps, self.rng = steps, np.random.default_rng(seed)
        self.perms, self.pos = [self.rng.permutation(g) for g in self.groups], [0] * len(self.groups)

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            batch = []
            for k, (g, b) in enumerate(zip(self.groups, self.sizes)):
                if self.pos[k] + b > len(g):
                    self.perms[k], self.pos[k] = self.rng.permutation(g), 0
                batch.extend(self.perms[k][self.pos[k]:self.pos[k] + b].tolist())
                self.pos[k] += b
            yield batch


def train_gate_unc(gate, ds, task_ids, K, alpha, tau, eps, lam_unc=1.0, h=0.01, epochs=5, per_task=16,
                   lr=1e-4, device='cpu', num_workers=0, n_anchors=None, seed=0, log=None):
    """Alg. A2, lines 1-28, on D_fit; `ds` yields (image, task, label), `task_ids` is the task of each row.

    "Until converged" is a fixed number of epochs, one epoch being ceil(|D_fit| / (K per_task)) steps."""
    if log is not None and per_task * alpha <= 1:
        log.warning(f'{per_task} samples per task with alpha = {alpha}: the anchor (score 1) carries about '
                    f'1/{per_task} >= alpha of the weight, so every soft quantile sits near 1 and L_unc '
                    'gives little signal; use --gate-per-task > 1/alpha.')
    gate.to(device)
    optimizer = torch.optim.Adam(gate.parameters(), lr=lr)
    steps = math.ceil(len(ds) / (K * per_task))
    sampler = StratifiedBatchSampler(task_ids, per_task, steps, seed)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=num_workers)
    for epoch in range(epochs):
        gate.train()
        ce_sum, unc_sum, correct, n, nb = 0., 0., 0, 0, 0
        for x, k, _ in tqdm(loader, desc=f'Training Gating (A2) {epoch + 1}/{epochs}'):
            x, k = x.to(device), k.to(device)
            logits = gate(x)                                                   # line 6
            loss_ce = F.cross_entropy(logits, k)                               # line 8
            loss_unc, _ = uncertainty_loss(logits.softmax(dim=1), k, K, tau, eps, alpha, h, n_anchors)  # 9-24
            loss = loss_ce + lam_unc * loss_unc                                # line 25
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()                                                   # line 26
            ce_sum += loss_ce.item() * len(k)
            unc_sum += loss_unc.item()
            correct += (logits.argmax(dim=1) == k).sum().item()
            n, nb = n + len(k), nb + 1
        if log is not None:
            log.info(f'gate epoch {epoch + 1}: CE {ce_sum / n:.4f}, L_unc {unc_sum / nb:.4f}, '
                     f'train acc {correct / n:.4f}')
    gate.eval()                                                                # line 28
    for p in gate.parameters():
        p.requires_grad = False
    return gate
