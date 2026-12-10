"""SMILE (Tang et al., 2024): zero-shot sparse mixture of low-rank experts, ported from FusionBench.

Sources: `fusion_bench/models/smile_moe/linear_from_module.py` (SmileGate, SmileCompressedLinear,
SmileMoELinear) and `method/smile_upscaling/smile_upscaling.py`; settings of the paper's eight-task
CLIP runs (`examples/smile_upscaling/clip-vit-base-patch32.sh`: gate_k = 16, k = 32, top_k = 1,
routing on the weight differences, `average_experts: false`).

Every linear layer of the image tower (q, k, v, out projections, both MLP layers, and the output
projection `proj`) becomes  y = W_0 x + b_0 + sum_{selected k} w_k (U_k S_k V_k^T x + b_k - b_0)
with a rank-k approximation of the task difference.  The router scores expert k by
||V_k[:, :gate_k]^T x||, routes every token to its top expert, and needs no data.  All other
parameters (embeddings, LayerNorms) stay pretrained.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .modules import (linear_modules, load_state, proj_as_module, proj_linear, set_module, to_explicit,
                      visual)


def _svd(w):
    """w = u diag(s) v^T with v (in, r)."""
    u, s, vh = torch.linalg.svd(w.float(), full_matrices=False)
    return u, s, vh.T


class SmileLinear(nn.Module):
    @torch.no_grad()
    def __init__(self, pretrained, finetuned, gate_k=16, k=32, top_k=1, device=None):
        super().__init__()
        self.top_k, self.in_features, self.out_features = top_k, pretrained.in_features, pretrained.out_features
        self.pretrained = pretrained
        K = len(finetuned)
        gates, us, svhs, biases = [], [], [], []
        for m in finetuned:
            diff = (m.weight - pretrained.weight).to(device or m.weight.device)
            u, s, v = _svd(diff)
            gates.append(v[:, :gate_k].T)                    # (gate_k, in)
            if k > 0:
                us.append(u[:, :k])                           # (out, k)
                svhs.append((s[:k] * v[:, :k]).T)            # (k, in)
            else:
                us.append(None)
                svhs.append(diff)
            biases.append(None if m.bias is None else (m.bias - pretrained.bias).to(diff.device))
        self.gate_k = gates[0].shape[0]
        self.register_buffer('gate', torch.cat(gates).cpu())  # (K * gate_k, in)
        self.dense = k <= 0
        if self.dense:
            self.register_buffer('w', torch.stack(svhs).cpu())  # (K, out, in)
        else:
            self.register_buffer('u', torch.stack(us).cpu())     # (K, out, k)
            self.register_buffer('svh', torch.stack(svhs).cpu())  # (K, k, in)
        self.has_bias = biases[0] is not None
        if self.has_bias:
            self.register_buffer('b', torch.stack(biases).cpu())  # (K, out)
        self.K = K

    def expert(self, e, x):
        y = F.linear(x, self.w[e]) if self.dense else F.linear(F.linear(x, self.svh[e]), self.u[e])
        return y + self.b[e] if self.has_bias else y

    def forward(self, hidden):
        shape = hidden.shape
        x = hidden.reshape(-1, self.in_features)
        out = self.pretrained(x)
        scores = F.linear(x, self.gate).view(x.shape[0], self.K, self.gate_k).norm(p=2, dim=2)
        weights, chosen = torch.topk(scores.softmax(dim=1), self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        moe = torch.zeros_like(out)
        for e in range(self.K):
            rows, slot = torch.where(chosen == e)
            if rows.numel():
                moe.index_add_(0, rows, self.expert(e, x[rows]) * weights[rows, slot, None])
        return (out + moe).reshape(*shape[:-1], self.out_features)


@torch.no_grad()
def build(ptm_encoder, fts, gate_k=16, k=32, top_k=1, device=None):
    """The SMILE encoder: pretrained weights, every linear layer of the image tower upscaled."""
    enc = to_explicit(ptm_encoder, split=True)
    task_encs = [to_explicit(load_state(ptm_encoder, ft), split=True) for ft in fts]
    for name, lin in linear_modules(enc).items():
        experts = [t.get_submodule(name) for t in task_encs]
        if all(torch.equal(e.weight, lin.weight) for e in experts):
            continue  # FusionBench skips layers whose experts were not trained
        set_module(enc, name, SmileLinear(lin, experts, gate_k, k, top_k, device))
    vis = visual(enc)
    if getattr(vis, 'proj', None) is not None:
        pre = proj_linear(vis.proj)
        experts = [proj_linear(visual(t).proj) for t in task_encs]
        proj_as_module(enc, SmileLinear(pre, experts, gate_k, k, top_k, device))
    del task_encs
    return enc.eval().requires_grad_(False)
