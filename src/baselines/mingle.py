"""MINGLE (Qiu et al., NeurIPS 2025): mixture of null-space gated low-rank experts for test-time
continual model merging, ported from the official code (github.com/zihuanqiu/MINGLE:
`fusion_bench/method/mingle/mingle.py`, `fusion_bench/models/lora_moe.py`, defaults of
`config/method/mingle/mingle.yaml`: lora_r 64, lora_layer [attn, mlp], 5 seed samples per class,
50 Adam steps at lr 1e-4, batch 16, subspace_k 3, gamma 1, beta 0.99, batch_reduce).

The tasks arrive one at a time in a seeded random order.  For task t every linear layer of the
attention and MLP modules gains a rank-r LoRA expert of its task vector, projected away from the
dominant subspace of the experts already there; the per-layer linear gate gets one new row, and the
old rows are frozen.  The new row is trained by distillation (T = 2) from the fine-tuned task model
on a few unlabeled samples of task t (here drawn from D_fit), with its gradient projected away from
the input subspaces of earlier tasks (adaptive relaxation).  Afterwards the input subspace of the
task is added to each layer's basis.  Only weights get experts; biases, LayerNorms, embeddings and
`proj` stay pretrained, as in the official code.  Inference is sample-wise (see README).
"""
import math
import random

import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from .modules import infinite, linear_modules, load_state, set_module, to_explicit


class LoRA(nn.Module):
    def __init__(self, delta, r):
        super().__init__()
        U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
        self.register_buffer('A', torch.diag(S[:r]) @ Vh[:r])  # (r, in)
        self.register_buffer('B', U[:, :r].contiguous())        # (out, r)

    def delta(self):
        return self.B @ self.A

    def forward(self, x):
        return F.linear(F.linear(x, self.A), self.B)


class Gate(nn.Module):
    """Depth-1 gate: frozen rows for the old experts, trainable rows for the new ones."""

    def __init__(self, hidden, n_old, n_new, init_lambda=0.0):
        super().__init__()
        self.frozen = nn.Linear(hidden, n_old) if n_old else None
        if self.frozen is not None:
            self.frozen.requires_grad_(False)
        self.trainable = nn.Linear(hidden, n_new)
        nn.init.normal_(self.trainable.weight, std=0.01)
        nn.init.constant_(self.trainable.bias, init_lambda)

    def forward(self, x):
        new = self.trainable(x)
        return new if self.frozen is None else torch.cat([self.frozen(x), new], dim=-1)


class LoRAMoE(nn.Module):
    def __init__(self, base, batch_first):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.experts = nn.ModuleList()
        self.gate = None
        self.batch_first, self.batch_reduce = batch_first, True
        self.U, self.h = None, None

    @property
    def in_features(self):
        return self.base.in_features

    @torch.no_grad()
    def add_expert(self, lora):
        n_old = len(self.experts)
        new = Gate(self.in_features, n_old, 1).to(self.base.weight.device)
        if n_old:
            old = self.gate
            if old.frozen is not None:
                new.frozen.weight[:old.frozen.out_features] = old.frozen.weight
                new.frozen.bias[:old.frozen.out_features] = old.frozen.bias
            new.frozen.weight[n_old - 1:] = old.trainable.weight
            new.frozen.bias[n_old - 1:] = old.trainable.bias
        self.gate = new
        self.experts.append(lora.to(self.base.weight.device))

    def merged_delta(self):
        return sum(e.delta() for e in self.experts)

    def forward(self, x):
        """x (B, L, in) if batch_first else (L, B, in); routing weights are token averages."""
        g = self.gate(x).mean(dim=1 if self.batch_first else 0)   # (B, E)
        if self.batch_reduce:
            g = g.mean(dim=0, keepdim=True)                       # (1, E)
        out = self.base(x)
        if not self.experts:
            return out
        # sum_e w_e B_e (A_e x) = [B_1 .. B_E] (w * [A_1 x; ..; A_E x]): the same sum, but autograd keeps
        # the rank-r projections instead of E full-width expert outputs (ViT-L-14 does not fit otherwise)
        A = torch.cat([e.A for e in self.experts])                 # (E r, in)
        B = torch.cat([e.B for e in self.experts], dim=1)          # (out, E r)
        ranks = torch.tensor([e.A.shape[0] for e in self.experts], device=g.device)
        w = torch.repeat_interleave(g, ranks, dim=1)                # (B or 1, E r)
        w = w.unsqueeze(1) if self.batch_first else w.unsqueeze(0)
        return out + F.linear(F.linear(x, A) * w, B)

    def project_gradient(self, grad, beta=0.99, gamma=1.0):
        """Adaptive soft projection away from the stored input subspace U (official `project_gradient`)."""
        if self.U is None or grad.dim() != 2 or grad.shape[1] != self.U.shape[0]:
            return grad
        U = self.U.to(grad.device)
        if self.h is None:
            self.h = torch.zeros(U.shape[1], device=grad.device)
        r = torch.mean(torch.abs(grad @ U) / (grad.norm(dim=1, keepdim=True) + 1e-12), dim=0)
        self.h = beta * self.h + (1 - beta) * r.detach()
        lam = torch.exp(-gamma * self.h)
        return grad - ((grad @ U) * lam.unsqueeze(0)) @ U.T


def _construct_delta(pre_w, task_w, previous):
    """Task vector of one layer, with the dominant subspace of the earlier experts removed."""
    tv = task_w - pre_w
    if previous is not None:
        # official: P = u^T tv v with full SVD bases, P[:eff, :eff] = 0, tv = u P v^T; that equals
        # tv - U_e U_e^T tv V_e V_e^T with the top-eff singular vectors, which a thin SVD gives.
        # (The official `.diag().fill_(0)` acts on a copy and is a no-op.)
        u, s, vh = torch.linalg.svd(previous, full_matrices=False)
        p = s / s.sum()
        p = p[p > 0]  # 0 log 0 = 0
        eff = int(torch.exp(-(p * torch.log(p)).sum()))
        Ue, Ve = u[:, :eff], vh[:eff].T
        tv = tv - Ue @ (Ue.T @ tv @ Ve) @ Ve.T
    return tv


def seed_subset(labels, per_class, rng):
    """Positions of `per_class` random samples of every class (official `select_seed_subset`)."""
    by_class = {}
    for i, y in enumerate(labels):
        by_class.setdefault(int(y), []).append(i)
    out = []
    for c in sorted(by_class):
        idx = by_class[c]
        out.extend(rng.sample(idx, per_class) if len(idx) >= per_class else idx)
    return out


def kd_loss(pred, soft, T=2.0):
    return -(torch.log_softmax(pred / T, dim=1) * torch.softmax(soft / T, dim=1)).sum() / pred.shape[0]


def run(ptm_encoder, fts, heads, seed_loaders, order, lora_r=64, steps=50, lr=1e-4, subspace_k=3,
        gamma=1.0, beta=0.99, device='cpu', log=None):
    """Merge the K tasks in `order`; `seed_loaders[k]` iterates over task k's seed samples (shuffled)."""
    enc = to_explicit(ptm_encoder, split=True).to(device)
    enc.requires_grad_(False)
    block_batch_first = getattr(ptm_encoder.model.visual.transformer.resblocks[0].attn, 'batch_first', False)
    names = [n for n in linear_modules(enc) if '.attn.' in n or '.mlp.' in n]
    # ExplicitAttention feeds its projections (B, L, D); the MLP sees the block's own layout
    batch_first = {n: True if '.attn.' in n else block_batch_first for n in names}
    pre = {n: enc.get_submodule(n).weight.detach().clone() for n in names}
    moes = {}
    for step_t, k in enumerate(order):
        task_enc = to_explicit(load_state(ptm_encoder, fts[k]), split=True).to(device).eval()
        with torch.no_grad():
            for n in names:
                if n not in moes:
                    moes[n] = LoRAMoE(enc.get_submodule(n), batch_first[n])
                    set_module(enc, n, moes[n])
                prev = moes[n].merged_delta() if len(moes[n].experts) else None
                delta = _construct_delta(pre[n], task_enc.get_submodule(n).weight.detach(), prev)
                moes[n].add_expert(LoRA(delta, lora_r))
        _adapt(enc, task_enc, heads[k].to(device), seed_loaders[k], moes, steps, lr, gamma, beta, device)
        _add_subspace(enc, heads[k].to(device), seed_loaders[k], moes, subspace_k, device)
        if log is not None:
            log.info(f'mingle: merged task {k} ({step_t + 1}/{len(order)})')
        del task_enc
    for m in moes.values():
        m.batch_reduce = False  # sample-wise routing at inference
    return enc.eval().requires_grad_(False)


def _adapt(enc, task_enc, head, loader, moes, steps, lr, gamma, beta, device):
    for m in moes.values():
        m.batch_reduce, m.h = True, None
        m.gate.trainable.requires_grad_(True)
    params = [p for m in moes.values() for p in m.gate.trainable.parameters()]
    optimizer = torch.optim.Adam(params, lr=lr)
    batches = infinite(loader)
    enc.train()
    for _ in tqdm(range(steps), desc='MINGLE TTA', leave=False):
        x = next(batches)[0].to(device)
        logits = head(enc(x))
        with torch.no_grad():
            teacher = head(task_enc(x))
        loss = kd_loss(logits, teacher, T=2.0)
        loss.backward()
        for m in moes.values():
            for p in m.gate.trainable.parameters():
                if p.grad is not None:
                    p.grad.data = m.project_gradient(p.grad.data, beta=beta, gamma=gamma)
        optimizer.step()
        optimizer.zero_grad()
    for m in moes.values():
        m.gate.trainable.requires_grad_(False)
        m.h = None
    enc.eval()


@torch.no_grad()
def _add_subspace(enc, head, loader, moes, subspace_k, device):
    """Top `subspace_k` directions of each MoE layer's input covariance on the task's seed samples."""
    cov, hooks = {}, []
    for n, m in moes.items():
        cov[n] = torch.zeros(m.in_features, m.in_features, device=device)

        def hook(mod, args, name=n):
            f = args[0].detach().reshape(-1, args[0].shape[-1]).float()
            cov[name] += f.T @ f
        hooks.append(m.register_forward_pre_hook(hook))
    for x, _, _ in loader:
        head(enc(x.to(device)))
    for h in hooks:
        h.remove()
    for n, m in moes.items():
        U, _, _ = torch.linalg.svd(cov[n], full_matrices=False)
        top = U[:, :subspace_k]
        m.U = top if m.U is None else torch.linalg.qr(torch.cat([m.U, top], dim=1))[0]


def task_order(K, seed):
    """The official run shuffles the model order with the run seed."""
    order = list(range(K))
    random.Random(seed).shuffle(order)
    return order
