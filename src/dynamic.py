"""Input-dependent merging of the dynamic layers, one gate vector per sample (spec Eq. 5, Note 2).

Mixture_of_Weights merges once per batch with the batch-mean gate and copies the result into the
model.  Here every sample has its own merged weights W(x) = sum_k p_k(x) W_k: the selected
sub-modules of the statically merged encoder are replaced by versions that hold the K task
tensors and build W(x) for the batch on the fly.
"""
import copy
import re
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from utils import gating_merge_param, ln_embed_param, sim_attn_cat, sim_FFN_cat

BLOCK_PARAM = re.compile(
    r'^model\.visual\.transformer\.resblocks\.(\d+)\.(ln_1|ln_2|attn|mlp\.c_fc|mlp\.c_proj)\.(.+)$')
CLASS_EMBED, POS_EMBED = 'model.visual.class_embedding', 'model.visual.positional_embedding'
# the patch embedding and the normalizations outside the blocks, which MoW's name filters leave static
VISUAL_PARAM = re.compile(r'^model\.visual\.(conv1|ln_pre|ln_post)\.(weight|bias)$')
VISUAL_EXTRA = ['model.visual.conv1.weight', 'model.visual.ln_pre.weight', 'model.visual.ln_pre.bias',
                'model.visual.ln_post.weight', 'model.visual.ln_post.bias']


def select_dynamic_params(ft_checks, m, model_name):
    """L_dyn (Alg. A, lines 5-11).

    The m attention and m MLP blocks whose weights are least similar across tasks (pairwise cosine
    similarity), chosen as in Mixture_of_Weights/src/main_mow_merge.py, plus all embedding and
    normalization modules (experiment.pdf): the patch embedding conv1, the class and positional
    embeddings, ln_pre, every block's ln_1 / ln_2, and ln_post.  Returns ({name: [K tensors]},
    info) with the chosen block indices in `info`.
    """
    args = SimpleNamespace(model=model_name, hyper_param_m=m)
    sim_attn, selected_attn, order_attn = sim_attn_cat(ft_checks, ['attn'], args=args)
    sim_ffn, selected_ffn, order_ffn = sim_FFN_cat(ft_checks, ['mlp'], args=args)
    ln_embed = ln_embed_param(ft_checks)
    extra = {n: [ft[n] for ft in ft_checks] for n in VISUAL_EXTRA if n in ft_checks[0]}
    selected = dict(list(selected_attn.items()) + list(selected_ffn.items()) + list(ln_embed.items())
                    + list(extra.items()))
    info = dict(attn_blocks=sorted(order_attn[:m]), mlp_blocks=sorted(order_ffn[:m]), visual_extra=list(extra),
                sim_attn=[float(s) for s in sim_attn], sim_mlp=[float(s) for s in sim_ffn])
    return selected, info


class GateContext:
    """The gate p (B, K) of the batch being forwarded, shared by all dynamic modules."""
    p = None


def _mix(ctx, stack):
    """sum_k p_k stack_k for each sample: (B, K) x (K, ...) -> (B, ...)."""
    p = ctx.p.to(stack.dtype)
    return (p @ stack.flatten(1)).view(p.shape[0], *stack.shape[1:])


class DynLayerNorm(nn.Module):
    def __init__(self, ctx, weight, bias, eps, batch_first):
        super().__init__()
        self.ctx, self.eps, self.batch_first = ctx, eps, batch_first
        self.register_buffer('weight', weight)  # (K, D)
        self.register_buffer('bias', bias)

    def forward(self, x):
        """`x` is (B, D), e.g. at ln_post, or (B, L, D) / (L, B, D) as set by `batch_first`."""
        orig_type = x.dtype
        w, b = _mix(self.ctx, self.weight), _mix(self.ctx, self.bias)
        if x.dim() == 3:
            dim = 1 if self.batch_first else 0
            w, b = w.unsqueeze(dim), b.unsqueeze(dim)
        x = F.layer_norm(x, x.shape[-1:], None, None, self.eps)
        return (x * w + b).to(orig_type)


class DynConv2d(nn.Module):
    """Bias-free convolution with per-sample weights.  A convolution is linear in its weight, so
    conv(x, sum_k p_k W_k) = sum_k p_k conv(x, W_k): one conv with the K weights stacked along the
    output channels, then each sample's K outputs are mixed with its gate."""

    def __init__(self, ctx, weight, stride, padding):
        super().__init__()
        self.ctx, self.stride, self.padding = ctx, stride, padding
        self.register_buffer('weight', weight)  # (K, out, in, kh, kw)

    def forward(self, x):
        K, C = self.weight.shape[:2]
        y = F.conv2d(x, self.weight.flatten(0, 1).to(x.dtype), stride=self.stride, padding=self.padding)
        y = y.view(x.shape[0], K, C, *y.shape[-2:])
        return torch.einsum('bk,bkchw->bchw', self.ctx.p.to(y.dtype), y)


class DynLinear(nn.Module):
    def __init__(self, ctx, weight, bias, batch_first):
        super().__init__()
        self.ctx, self.batch_first = ctx, batch_first
        self.register_buffer('weight', weight)  # (K, out, in)
        self.register_buffer('bias', bias)      # (K, out)

    def forward(self, x):
        if not self.batch_first:
            x = x.transpose(0, 1)
        x = torch.baddbmm(_mix(self.ctx, self.bias).unsqueeze(1), x,
                          _mix(self.ctx, self.weight).transpose(1, 2))
        return x if self.batch_first else x.transpose(0, 1)


class DynMultiheadAttention(nn.Module):
    """Self-attention with per-sample projections; call signature of nn.MultiheadAttention."""

    def __init__(self, ctx, in_proj_weight, in_proj_bias, out_proj_weight, out_proj_bias,
                 num_heads, batch_first):
        super().__init__()
        self.ctx, self.num_heads, self.batch_first = ctx, num_heads, batch_first
        self.register_buffer('in_proj_weight', in_proj_weight)    # (K, 3D, D)
        self.register_buffer('in_proj_bias', in_proj_bias)        # (K, 3D)
        self.register_buffer('out_proj_weight', out_proj_weight)  # (K, D, D)
        self.register_buffer('out_proj_bias', out_proj_bias)      # (K, D)

    def forward(self, query, key=None, value=None, need_weights=False, attn_mask=None,
                key_padding_mask=None):
        assert (key is None or key is query) and (value is None or value is query), 'self-attention only'
        assert attn_mask is None and key_padding_mask is None and not need_weights
        x = query if self.batch_first else query.transpose(0, 1)
        B, L, D = x.shape
        qkv = torch.baddbmm(_mix(self.ctx, self.in_proj_bias).unsqueeze(1), x,
                            _mix(self.ctx, self.in_proj_weight).transpose(1, 2))
        q, k, v = qkv.view(B, L, 3, self.num_heads, D // self.num_heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, D)
        x = torch.baddbmm(_mix(self.ctx, self.out_proj_bias).unsqueeze(1), x,
                          _mix(self.ctx, self.out_proj_weight).transpose(1, 2))
        return (x if self.batch_first else x.transpose(0, 1)), None


class DynamicEncoder(nn.Module):
    """Statically merged image encoder whose L_dyn parameters are merged per sample.

    `static_encoder`: an ImageEncoder holding the static merge (left untouched; a copy is used).
    `dyn_params`: {parameter name: [K tensors]} as returned by `select_dynamic_params`.
    Entries outside `model.visual` (text-tower leftovers that the image forward never reads) are
    listed in `self.ignored`.
    """

    def __init__(self, static_encoder, dyn_params):
        super().__init__()
        self.ctx = GateContext()
        self.encoder = copy.deepcopy(static_encoder)
        visual = self.encoder.model.visual
        blocks = visual.transformer.resblocks
        batch_first = getattr(blocks[0].attn, 'batch_first', False)

        groups, top, embeds, self.ignored = {}, {}, {}, []
        for name, tensors in dyn_params.items():
            stack = torch.stack([t.detach().float().cpu() for t in tensors])
            match, top_match = BLOCK_PARAM.match(name), VISUAL_PARAM.match(name)
            if match:
                groups.setdefault((int(match.group(1)), match.group(2)), {})[match.group(3)] = stack
            elif top_match:
                top.setdefault(top_match.group(1), {})[top_match.group(2)] = stack
            elif name in (CLASS_EMBED, POS_EMBED):
                embeds[name] = stack
            elif name.startswith('model.visual.'):
                raise ValueError(f'No per-sample implementation for dynamic parameter {name}')
            else:
                self.ignored.append(name)

        for (i, module), t in groups.items():
            block = blocks[i]
            if module in ('ln_1', 'ln_2'):
                assert set(t) == {'weight', 'bias'}, (i, module, sorted(t))
                new = DynLayerNorm(self.ctx, t['weight'], t['bias'], getattr(block, module).eps, batch_first)
                setattr(block, module, new)
            elif module == 'attn':
                assert set(t) == {'in_proj_weight', 'in_proj_bias', 'out_proj.weight', 'out_proj.bias'}, (i, sorted(t))
                block.attn = DynMultiheadAttention(
                    self.ctx, t['in_proj_weight'], t['in_proj_bias'], t['out_proj.weight'],
                    t['out_proj.bias'], block.attn.num_heads, batch_first)
            else:
                assert set(t) == {'weight', 'bias'}, (i, module, sorted(t))
                setattr(block.mlp, module.split('.')[1], DynLinear(self.ctx, t['weight'], t['bias'], batch_first))

        for module, t in top.items():
            old = getattr(visual, module)
            if module == 'conv1':
                assert set(t) == {'weight'} and old.bias is None, sorted(t)
                assert old.groups == 1 and tuple(old.dilation) == (1, 1)
                new = DynConv2d(self.ctx, t['weight'], old.stride, old.padding)
            else:  # ln_pre sees (B, L, D) before the NLD -> LND permute; ln_post sees (B, D)
                assert set(t) == {'weight', 'bias'}, (module, sorted(t))
                new = DynLayerNorm(self.ctx, t['weight'], t['bias'], old.eps, batch_first=True)
            setattr(visual, module, new)

        # Embeddings are parameters read inside the forward, not modules.  They enter additively
        # just before ln_pre, so the per-sample correction sum_k p_k (E_k - E_static) goes there.
        if embeds:
            K = len(next(iter(embeds.values())))
            delta = torch.zeros(K, *visual.positional_embedding.shape)
            if POS_EMBED in embeds:
                delta += embeds[POS_EMBED] - visual.positional_embedding.detach().float().cpu()
            if CLASS_EMBED in embeds:
                delta[:, 0] += embeds[CLASS_EMBED] - visual.class_embedding.detach().float().cpu()
            self.register_buffer('embed_delta', delta)
            visual.ln_pre.register_forward_pre_hook(self._add_embed_delta)  # on the dynamic ln_pre if replaced
        self.dynamic_modules = sorted(top) + sorted(groups)

    def _add_embed_delta(self, module, args):
        x = args[0]
        return (x + _mix(self.ctx, self.embed_delta).to(x.dtype),)

    def forward(self, images, p):
        """`p` (B, K): each sample's own gate vector.  Returns h_M(x), (B, feature_dim)."""
        assert p.shape[0] == images.shape[0]
        self.ctx.p = p
        try:
            return self.encoder(images)
        finally:
            self.ctx.p = None


@torch.no_grad()
def self_check(dynamic_encoder, static_encoder, dyn_params, device='cpu', n=4, seed=0):
    """Largest relative gap between DynamicEncoder and the explicit Mixture_of_Weights merge.

    The reference merges with `gating_merge_param` and copies the result into a model, one
    sample at a time; the gates tested are one-hot for all but the last sample, which is soft.
    """
    K = len(next(iter(dyn_params.values())))
    size = getattr(static_encoder.model.visual, 'image_size', 224)
    size = size if isinstance(size, int) else size[0]
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, size, size, generator=gen)
    p = torch.eye(K)[torch.arange(n) % K]
    p[-1] = torch.rand(K, generator=gen).softmax(0)

    dynamic_encoder.to(device).eval()
    out = dynamic_encoder(x.to(device), p.to(device)).float().cpu()
    err = 0.
    for b in range(n):
        ref = copy.deepcopy(static_encoder).eval()
        merged = gating_merge_param(dyn_params, p[b:b + 1])
        for name, param in ref.named_parameters():
            if name in merged:
                param.data.copy_(merged[name])
        r = ref.to(device)(x[b:b + 1].to(device)).float().cpu()[0]
        err = max(err, ((out[b] - r).abs().max() / r.abs().max()).item())
    return err
