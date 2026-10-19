"""Per-sample dynamic merging equals an explicit merge. Run: python tests/test_dynamic.py (or pytest)."""
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from dynamic import (DynamicEncoder, DynConv2d, DynLayerNorm, DynLinear,  # noqa: E402
                     DynMultiheadAttention, GateContext, select_dynamic_params, self_check)

K, B, L, D, H = 3, 4, 7, 16, 4


def _gates(seed):
    """One-hot rows and soft rows, all different."""
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(B, K, generator=g).softmax(1)
    p[0] = torch.eye(K)[1]
    return p


def _mixed(stack, p_row):
    return torch.einsum("k,k...->...", p_row, stack)


def _check(dyn, make_ref, ctx, batch_first):
    """`make_ref(p_row)` builds the stock module with weights merged for one sample."""
    torch.manual_seed(0)
    p = _gates(1)
    x = torch.randn(B, L, D) if batch_first else torch.randn(L, B, D)
    ctx.p = p
    out = dyn(x)
    for b in range(B):
        xb = x[b:b + 1] if batch_first else x[:, b:b + 1]
        ob = out[b:b + 1] if batch_first else out[:, b:b + 1]
        assert torch.allclose(ob, make_ref(p[b])(xb), atol=1e-5)


def test_layer_norm():
    for batch_first in [True, False]:
        ctx, w, b = GateContext(), torch.randn(K, D), torch.randn(K, D)

        def ref(p):
            m = nn.LayerNorm(D)
            m.weight.data, m.bias.data = _mixed(w, p), _mixed(b, p)
            return m
        _check(DynLayerNorm(ctx, w, b, 1e-5, batch_first), ref, ctx, batch_first)


def test_layer_norm_2d():
    """ln_post: (B, D) inputs."""
    ctx, w, b = GateContext(), torch.randn(K, D), torch.randn(K, D)
    p, x = _gates(2), torch.randn(B, D)
    ctx.p = p
    out = DynLayerNorm(ctx, w, b, 1e-5, True)(x)
    for i in range(B):
        m = nn.LayerNorm(D)
        m.weight.data, m.bias.data = _mixed(w, p[i]), _mixed(b, p[i])
        assert torch.allclose(out[i:i + 1], m(x[i:i + 1]), atol=1e-5)


def test_conv2d():
    """conv1: the patch embedding, bias-free, stride = kernel."""
    ctx, w = GateContext(), torch.randn(K, D, 3, 4, 4)
    p, x = _gates(3), torch.randn(B, 3, 16, 16)
    ctx.p = p
    out = DynConv2d(ctx, w, (4, 4), (0, 0))(x)
    for i in range(B):
        m = nn.Conv2d(3, D, 4, stride=4, bias=False)
        m.weight.data = _mixed(w, p[i])
        assert torch.allclose(out[i:i + 1], m(x[i:i + 1]), atol=1e-4)


def test_linear():
    for batch_first in [True, False]:
        ctx, w, b = GateContext(), torch.randn(K, 2 * D, D), torch.randn(K, 2 * D)

        def ref(p):
            m = nn.Linear(D, 2 * D)
            m.weight.data, m.bias.data = _mixed(w, p), _mixed(b, p)
            return m
        _check(DynLinear(ctx, w, b, batch_first), ref, ctx, batch_first)


def test_multihead_attention():
    for batch_first in [True, False]:
        ctx = GateContext()
        iw, ib = torch.randn(K, 3 * D, D) / 4, torch.randn(K, 3 * D)
        ow, ob = torch.randn(K, D, D) / 4, torch.randn(K, D)

        def ref(p):
            m = nn.MultiheadAttention(D, H, batch_first=batch_first)
            m.in_proj_weight.data, m.in_proj_bias.data = _mixed(iw, p), _mixed(ib, p)
            m.out_proj.weight.data, m.out_proj.bias.data = _mixed(ow, p), _mixed(ob, p)
            return lambda x: m(x, x, x, need_weights=False)[0]
        dyn = DynMultiheadAttention(ctx, iw, ib, ow, ob, H, batch_first)
        _check(lambda x: dyn(x, x, x, need_weights=False)[0], ref, ctx, batch_first)


def _clip_encoder():
    """Randomly initialised ViT-B-32 wrapped as src/modeling.py's ImageEncoder, no downloads."""
    import open_clip
    from modeling import ImageEncoder
    enc = ImageEncoder.__new__(ImageEncoder)
    nn.Module.__init__(enc)
    enc.model = open_clip.create_model("ViT-B-32", pretrained="")  # 2.0.2 calls pretrained.lower()
    delattr(enc.model, "transformer")
    return enc.eval()


def test_dynamic_encoder_matches_explicit_merge():
    try:
        import open_clip  # noqa: F401
    except ImportError:
        print("  open_clip not installed: skipped")
        return
    torch.manual_seed(0)
    static = _clip_encoder()
    ptm = static.state_dict()
    fts = [{k: v + 0.05 * v.std() * torch.randn_like(v) if v.is_floating_point() and v.numel() > 1 else v.clone()
            for k, v in ptm.items()} for _ in range(K)]
    dyn_params, info = select_dynamic_params(fts, 2, "ViT-B-32")
    assert len(info["attn_blocks"]) == 2 and len(info["mlp_blocks"]) == 2

    dyn = DynamicEncoder(static, dyn_params)
    # conv1, ln_pre, ln_post + 12 blocks x (ln_1, ln_2) + 2 attention + 2 x (c_fc, c_proj), and both visual embeddings
    assert len(dyn.dynamic_modules) == 3 + 24 + 2 + 4 and hasattr(dyn, "embed_delta")
    visual = dyn.encoder.model.visual
    assert (isinstance(visual.conv1, DynConv2d) and isinstance(visual.ln_pre, DynLayerNorm)
            and isinstance(visual.ln_post, DynLayerNorm))
    assert all(not n.startswith("model.visual.") for n in dyn.ignored)
    err = self_check(dyn, static, dyn_params, n=4)
    print(f"  max relative gap to the explicit merge: {err:.2e}")
    assert err < 1e-4

    # the gate matters, and a sample's output does not depend on the rest of its batch
    x = torch.randn(3, 3, 224, 224)
    p = torch.tensor([[1., 0, 0], [0, 1., 0], [.2, .3, .5]])
    with torch.no_grad():
        out = dyn(x, p)
        assert not torch.allclose(dyn(x[:1], p[:1]), dyn(x[:1], p[1:2]), atol=1e-4)
        for b in range(3):
            assert torch.allclose(out[b:b + 1], dyn(x[b:b + 1], p[b:b + 1]), atol=1e-4)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
