"""Shared building blocks for the baselines.

open_clip's attention is an `nn.MultiheadAttention`: its fused `in_proj_weight` is not an
`nn.Linear`, and its `out_proj` is read inside the functional attention, so forward hooks never
fire on it.  The ports of RegMean, SMILE and MINGLE (written for Hugging Face CLIP, whose
q/k/v/out projections are separate `nn.Linear` modules) need real modules there.
`ExplicitAttention` computes the same self-attention with `qkv` and `out_proj` as modules;
`SplitQKV` further splits `qkv` into q, k and v so that each can be replaced on its own.
"""
import copy
import re

import torch
from torch import nn
from torch.nn import functional as F

BLOCK = re.compile(r'^model\.visual\.transformer\.resblocks\.(\d+)\.')


def visual(encoder):
    return encoder.model.visual


def blocks(encoder):
    return visual(encoder).transformer.resblocks


def is_batch_first(encoder):
    return getattr(blocks(encoder)[0].attn, 'batch_first', False)


class SplitQKV(nn.Module):
    """y = [q(x), k(x), v(x)] for three modules acting on the same input."""

    def __init__(self, q, k, v):
        super().__init__()
        self.q, self.k, self.v = q, k, v

    def forward(self, x):
        return torch.cat([self.q(x), self.k(x), self.v(x)], dim=-1)


class ExplicitAttention(nn.Module):
    """Self-attention with the call signature of nn.MultiheadAttention (no masks, no weights).

    `qkv` maps (B, L, D) to (B, L, 3D) and `out_proj` maps (B, L, D) to (B, L, D); both are
    modules, so they can be hooked or replaced.  Numerically equal to the module it replaces."""

    def __init__(self, mha, split=False):
        super().__init__()
        D = mha.embed_dim
        self.num_heads, self.batch_first = mha.num_heads, getattr(mha, 'batch_first', False)
        w, b = mha.in_proj_weight.detach().clone(), mha.in_proj_bias.detach().clone()
        if split:
            lins = []
            for i in range(3):
                lin = nn.Linear(D, D)
                lin.weight.data.copy_(w[i * D:(i + 1) * D])
                lin.bias.data.copy_(b[i * D:(i + 1) * D])
                lins.append(lin)
            self.qkv = SplitQKV(*lins)
        else:
            self.qkv = nn.Linear(D, 3 * D)
            self.qkv.weight.data.copy_(w)
            self.qkv.bias.data.copy_(b)
        self.out_proj = nn.Linear(D, D)
        self.out_proj.weight.data.copy_(mha.out_proj.weight.detach())
        self.out_proj.bias.data.copy_(mha.out_proj.bias.detach())

    def forward(self, query, key=None, value=None, need_weights=False, attn_mask=None, key_padding_mask=None):
        assert (key is None or key is query) and (value is None or value is query), 'self-attention only'
        assert attn_mask is None and key_padding_mask is None and not need_weights
        x = query if self.batch_first else query.transpose(0, 1)
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.num_heads, D // self.num_heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, D)
        x = self.out_proj(x)
        return (x if self.batch_first else x.transpose(0, 1)), None


def to_explicit(encoder, split=False, inplace=False):
    """A copy of `encoder` (an ImageEncoder) whose attention modules are ExplicitAttention."""
    enc = encoder if inplace else copy.deepcopy(encoder)
    for blk in blocks(enc):
        if isinstance(blk.attn, nn.MultiheadAttention):
            blk.attn = ExplicitAttention(blk.attn, split=split)
    return enc


def linear_modules(encoder, include_proj=False):
    """{module name: nn.Linear} of the image tower in an explicit encoder (q/k/v/out, c_fc, c_proj)."""
    out = {n: m for n, m in encoder.named_modules()
           if isinstance(m, nn.Linear) and n.startswith('model.visual.transformer.')}
    if include_proj and isinstance(getattr(visual(encoder), 'proj_module', None), nn.Module):
        out['model.visual.proj_module'] = visual(encoder).proj_module
    return out


def set_module(root, name, module):
    parent, _, child = name.rpartition('.')
    setattr(root.get_submodule(parent) if parent else root, child, module)


class _ProjHook:
    def __init__(self, module):
        self.module = module

    def __call__(self, mod, args, out):
        return self.module(out)


def proj_as_module(encoder, module):
    """Replace `visual.proj` (features = pooled @ proj) by `module` applied to the pooled output.

    The image tower then returns ln_post(pooled) and a forward hook applies `module` to it."""
    vis = visual(encoder)
    vis.proj = None
    vis.proj_module = module
    vis.register_forward_hook(_ProjHook(module))
    return encoder


def proj_linear(proj):
    """nn.Linear(D, E, bias=False) with weight proj^T, the map x -> x @ proj."""
    lin = nn.Linear(proj.shape[0], proj.shape[1], bias=False)
    lin.weight.data.copy_(proj.detach().T)
    return lin


def floats(state):
    return [k for k, v in state.items() if v.is_floating_point()]


def load_state(encoder, state):
    """A copy of `encoder` holding `state`."""
    enc = copy.deepcopy(encoder)
    enc.load_state_dict(state)
    return enc


def entropy(logits):
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1)


def infinite(loader):
    while True:
        empty = True
        for batch in loader:
            empty = False
            yield batch
        if empty:
            raise ValueError('the loader yields no batch (fewer samples than one batch with drop_last?)')
