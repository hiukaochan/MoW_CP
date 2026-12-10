"""Checks of the baseline ports against exact special cases. Run: python tests/test_baselines.py (or pytest).

A randomly initialised open_clip ViT-B-32 (no download) plays the pretrained encoder; "fine-tuned"
models are perturbations of it.
"""
import os
import sys
from collections import OrderedDict

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import static_merge  # noqa: E402
from baselines import free, mingle, modules, smile, static, wemoe  # noqa: E402

open_clip = pytest.importorskip("open_clip")
K = 3


def _encoder():
    from modeling import ImageEncoder
    enc = ImageEncoder.__new__(ImageEncoder)
    nn.Module.__init__(enc)
    enc.model = open_clip.create_model("ViT-B-32", pretrained="")
    delattr(enc.model, "transformer")
    return enc.eval()


def _tiny_encoder():
    """A 2-block CLIP image tower (width 64, 32x32 images) for the slower end-to-end checks."""
    from modeling import ImageEncoder
    from open_clip.model import CLIP
    enc = ImageEncoder.__new__(ImageEncoder)
    nn.Module.__init__(enc)
    torch.manual_seed(0)
    enc.model = CLIP(embed_dim=32, vision_cfg=dict(layers=2, width=64, head_width=16, patch_size=8, image_size=32),
                     text_cfg=dict(context_length=8, vocab_size=100, width=32, heads=2, layers=1))
    delattr(enc.model, "transformer")
    return enc.eval()


def _finetuned(ptm, scale=0.05, only=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(K):
        ft = {}
        for k, v in ptm.items():
            hit = v.is_floating_point() and v.numel() > 1 and k.startswith("model.visual.")
            if only is not None:
                hit = hit and only(k)
            ft[k] = v + scale * v.std() * torch.randn(v.shape, generator=g) if hit else v.clone()
        out.append(ft)
    return out


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    enc = _encoder()
    x = torch.randn(2, 3, 224, 224)
    return enc, x


class _Head(nn.Module):
    def __init__(self, n, dim=512):
        super().__init__()
        self.lin = nn.Linear(dim, n)
        self.weight = self.lin.weight

    def forward(self, h):
        return self.lin(h)


def _loaders(n_batches=2, batch=2, seed=0, size=224):
    g = torch.Generator().manual_seed(seed)
    data = [(torch.randn(batch, 3, size, size, generator=g), torch.full((batch,), k), torch.zeros(batch, dtype=torch.long))
            for k in range(K) for _ in range(n_batches)]
    return [[d for d in data if int(d[1][0]) == k] for k in range(K)]


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("batch_first", [False, True])
def test_explicit_attention_matches_mha(split, batch_first):
    torch.manual_seed(0)
    mha = nn.MultiheadAttention(16, 4, batch_first=batch_first)
    x = torch.randn(3, 5, 16)
    ref = mha(x, x, x, need_weights=False)[0]
    out = modules.ExplicitAttention(mha, split=split)(x, x, x, need_weights=False)[0]
    assert torch.allclose(out, ref, atol=1e-5)


def test_explicit_encoder_and_proj_module(setup):
    enc, x = setup
    with torch.no_grad():
        ref = enc(x)
        assert torch.allclose(modules.to_explicit(enc)(x), ref, atol=1e-4)
        ex = modules.to_explicit(enc, split=True)
        modules.proj_as_module(ex, modules.proj_linear(modules.visual(enc).proj))
        assert torch.allclose(ex(x), ref, atol=1e-4)


def test_fisher_uniform_weights_is_average(setup, monkeypatch):
    enc, _ = setup
    ptm = enc.state_dict()
    fts = _finetuned(ptm)
    monkeypatch.setattr(static, "fisher_weights",
                        lambda e, h, b, n, d: {k: torch.ones_like(p) for k, p in e.named_parameters()
                                               if k.startswith("model.visual.")})
    merged = static.fisher_merge(enc, fts, [None] * K, [None] * K)
    avg = static_merge.weight_average(ptm, fts)
    for k in ptm:
        assert torch.allclose(merged[k].float(), avg[k].float(), atol=1e-5), k


def test_fisher_weights_runs(setup):
    enc, _ = setup
    head = _Head(4)
    F = static.fisher_weights(modules.load_state(enc, enc.state_dict()), head,
                              iter(_loaders(n_batches=2)[0]), num_examples=4)
    assert all((f >= 0).all() for f in F.values()) and "model.visual.conv1.weight" in F


def test_regmean_identity_grams_is_average(setup, monkeypatch):
    enc, _ = setup
    ptm = enc.state_dict()
    fts = _finetuned(ptm)
    real = static.regmean_grams

    def identity_grams(e, b, n, d):
        out = real(e, iter(_loaders(n_batches=1, batch=1)[0]), 1, d)
        return {name: (torch.eye(g.shape[0], dtype=torch.float64), w) for name, (g, w) in out.items()}
    monkeypatch.setattr(static, "regmean_grams", identity_grams)
    merged = static.regmean_merge(enc, fts, [None] * K)
    avg = static_merge.weight_average(ptm, fts)
    for k in ptm:
        assert torch.allclose(merged[k].float(), avg[k].float(), atol=1e-5), k


def test_regmean_grams(setup):
    enc, _ = setup
    grams = static.regmean_grams(enc, iter(_loaders(n_batches=1, batch=2)[0]), 2)
    names = set(grams)
    assert "model.visual.transformer.resblocks.0.attn.qkv" in names
    assert "model.visual.transformer.resblocks.11.mlp.c_proj" in names
    assert static._param_of("model.visual.transformer.resblocks.0.attn.qkv") == \
        "model.visual.transformer.resblocks.0.attn.in_proj_weight"
    g, w = grams["model.visual.transformer.resblocks.3.mlp.c_fc"]
    assert torch.allclose(g, g.T) and torch.linalg.eigvalsh(g).min() > -1e-6 and w.shape == (3072, 768)


def _zero_routers(enc):
    for m in enc.modules():
        if isinstance(m, wemoe.Depth2Gate):
            nn.init.zeros_(m.fc1.weight)
            nn.init.zeros_(m.fc2.weight)


@pytest.mark.parametrize("sparse", [False, True])
def test_wemoe_at_constant_routing_is_task_arithmetic(setup, sparse):
    enc, x = setup
    ptm = enc.state_dict()
    fts = _finetuned(ptm)
    moe = wemoe.build(enc, fts, 0.3, shared_gate=sparse, prune_ratio=0.0)
    _zero_routers(moe)
    ta = modules.load_state(enc, static_merge.task_arithmetic(ptm, fts, 0.3))
    with torch.no_grad():
        ref = ta(x)
        for reduce in (True, False):
            wemoe.set_batch_reduce(moe, reduce)
            assert torch.allclose(moe(x), ref, atol=1e-4)
    routers = {id(m) for m in moe.modules() if isinstance(m, wemoe.Depth2Gate)}
    assert len(routers) == (1 if sparse else 12)


def test_wemoe_sample_wise_and_pruning(setup):
    enc, x = setup
    fts = _finetuned(enc.state_dict())
    moe = wemoe.build(enc, fts, 0.3, shared_gate=True, prune_ratio=0.9)
    mlp = modules.blocks(moe)[0].mlp
    tv = mlp.tv_0
    assert abs((tv != 0).float().mean().item() - 0.1) < 0.01
    wemoe.set_batch_reduce(moe, False)
    with torch.no_grad():
        out = moe(x)
        for b in range(2):
            assert torch.allclose(out[b:b + 1], moe(x[b:b + 1]), atol=1e-4)


def test_wemoe_adaptation_trains_routers_only(setup):
    enc, _ = setup
    fts = _finetuned(enc.state_dict())
    moe = wemoe.build(enc, fts, 0.3)
    before = {n: p.clone() for n, p in moe.named_parameters()}
    heads = [_Head(4) for _ in range(K)]
    moe = wemoe.test_time_adaptation(moe, heads, _loaders(), steps=2, lr=1e-2)
    changed = {n for n, p in moe.named_parameters() if not torch.equal(p, before[n])}
    assert changed and all(".router." in n for n in changed)


def test_smile_single_dense_expert_is_finetuned(setup):
    enc, x = setup
    ptm = enc.state_dict()
    lin = lambda k: (".attn." in k or ".mlp." in k or k.endswith("visual.proj"))  # noqa: E731
    ft = _finetuned(ptm, only=lin)[:1]
    model = smile.build(enc, ft, gate_k=4, k=0)
    with torch.no_grad():
        assert torch.allclose(model(x), modules.load_state(enc, ft[0])(x), atol=1e-4)


def test_smile_routes_tokens_to_one_low_rank_expert(setup):
    enc, x = setup
    fts = _finetuned(enc.state_dict())
    model = smile.build(enc, fts, gate_k=4, k=8)
    layer = model.get_submodule("model.visual.transformer.resblocks.0.mlp.c_fc")
    assert isinstance(layer, smile.SmileLinear) and layer.u.shape == (K, 3072, 8) and layer.gate.shape == (K * 4, 768)
    with torch.no_grad():
        out = model(x)
        assert out.shape == (2, 512)
        assert torch.allclose(out[:1], model(x[:1]), atol=1e-4)  # token routing: no batch dependence


def test_mingle_pieces():
    torch.manual_seed(0)
    delta = torch.randn(6, 4)
    assert torch.allclose(mingle.LoRA(delta, 4).delta(), delta, atol=1e-5)
    assert torch.linalg.matrix_rank(mingle.LoRA(delta, 2).delta()) == 2
    rng = __import__("random").Random(0)
    labels = [0] * 7 + [1] * 3 + [2] * 6
    pick = mingle.seed_subset(labels, 5, rng)
    counts = np.bincount(np.array(labels)[pick])
    assert counts.tolist() == [5, 3, 5]
    tv = mingle._construct_delta(torch.zeros(6, 4), delta, None)
    assert torch.allclose(tv, delta)
    projected = mingle._construct_delta(torch.zeros(6, 4), delta, previous=delta)
    assert projected.norm() < delta.norm()
    # the thin-SVD form equals the official full-basis projection
    prev = torch.randn(6, 2) @ torch.randn(2, 4) + 0.01 * torch.randn(6, 4)
    u, s, vh = torch.linalg.svd(prev, full_matrices=True)
    p = s / s.sum()
    eff = int(torch.exp(-(p * torch.log(p)).sum()))
    P = u.T @ delta @ vh.T
    P[:eff, :eff] = 0
    assert torch.allclose(mingle._construct_delta(torch.zeros(6, 4), delta, prev), u @ P @ vh, atol=1e-5)
    # gate rows: old ones frozen and copied, one new trainable row
    moe = mingle.LoRAMoE(nn.Linear(4, 6), batch_first=True)
    moe.add_expert(mingle.LoRA(delta, 2))
    w0 = moe.gate.trainable.weight.detach().clone()
    moe.add_expert(mingle.LoRA(delta, 2))
    assert torch.equal(moe.gate.frozen.weight[0], w0[0]) and not moe.gate.frozen.weight.requires_grad
    x = torch.randn(3, 5, 4)
    moe.batch_reduce = False
    out = moe(x)
    assert torch.allclose(out[1:2], moe(x[1:2]), atol=1e-6)
    g = moe.gate(x).mean(1)
    ref = moe.base(x) + sum(g[:, e].view(-1, 1, 1) * F_lin(x, moe.experts[e].delta()) for e in range(2))
    assert torch.allclose(out, ref, atol=1e-5)


def F_lin(x, w):
    return torch.nn.functional.linear(x, w)


def test_mingle_run_end_to_end():
    enc = _tiny_encoder()
    x = torch.randn(2, 3, 32, 32)
    fts = _finetuned(enc.state_dict())
    heads = [_Head(4, dim=32) for _ in range(K)]
    loaders = _loaders(n_batches=1, batch=2, size=32)
    model = mingle.run(enc, fts, heads, loaders, [2, 0, 1], lora_r=4, steps=2, lr=1e-2, subspace_k=2)
    layer = model.get_submodule("model.visual.transformer.resblocks.0.mlp.c_fc")
    assert isinstance(layer, mingle.LoRAMoE) and len(layer.experts) == K and layer.U.shape == (64, 2 * K)
    q = model.get_submodule("model.visual.transformer.resblocks.1.attn.qkv.q")
    assert isinstance(q, mingle.LoRAMoE) and q.batch_first
    with torch.no_grad():
        out = model(x)
        assert torch.allclose(out[:1], model(x[:1]), atol=1e-4)


def _seq_first(enc):
    """The same encoder with its blocks run on (L, B, D) inputs, as in open_clip 2.0.2."""
    vis = modules.visual(enc)
    vis.transformer.batch_first = False
    for blk in vis.transformer.resblocks:
        blk.attn.batch_first = False
    return enc


@pytest.mark.parametrize("seq_first", [False, True])
def test_layouts(seq_first):
    """Every per-sample method on the tiny tower, with batch-first and sequence-first blocks."""
    enc = _tiny_encoder()
    x = torch.randn(3, 3, 32, 32)
    with torch.no_grad():
        ref_bf = enc(x)
    if seq_first:
        enc = _seq_first(enc)
        assert not modules.is_batch_first(enc)
    ptm = enc.state_dict()
    fts = _finetuned(ptm)
    with torch.no_grad():
        assert torch.allclose(enc(x), ref_bf, atol=1e-5)
        assert torch.allclose(modules.to_explicit(enc, split=True)(x), ref_bf, atol=1e-5)
        # WEMoE at constant routing = Task Arithmetic; sample-wise outputs do not depend on the batch
        moe = wemoe.build(enc, fts, 0.3)
        _zero_routers(moe)
        ta = modules.load_state(enc, static_merge.task_arithmetic(ptm, fts, 0.3))
        wemoe.set_batch_reduce(moe, False)
        assert torch.allclose(moe(x), ta(x), atol=1e-5)
        moe = wemoe.build(enc, fts, 0.3)
        wemoe.set_batch_reduce(moe, False)
        out = moe(x)
        assert all(torch.allclose(out[b:b + 1], moe(x[b:b + 1]), atol=1e-5) for b in range(3))
        # SMILE with one dense expert = the fine-tuned model (only linear layers differ)
        lin = lambda k: (".attn." in k or ".mlp." in k or k.endswith("visual.proj"))  # noqa: E731
        ft1 = _finetuned(ptm, only=lin)[:1]
        assert torch.allclose(smile.build(enc, ft1, gate_k=4, k=0)(x), modules.load_state(enc, ft1[0])(x), atol=1e-5)
    # MINGLE: sample-wise routing at inference
    model = mingle.run(enc, fts, [_Head(4, dim=32) for _ in range(K)], _loaders(1, 2, size=32), [1, 2, 0],
                       lora_r=4, steps=2, lr=1e-2, subspace_k=2)
    with torch.no_grad():
        out = model(x)
        assert all(torch.allclose(out[b:b + 1], model(x[b:b + 1]), atol=1e-5) for b in range(3))
    grams = static.regmean_grams(enc, iter(_loaders(1, 2, size=32)[0]), 2)
    assert grams["model.visual.transformer.resblocks.1.mlp.c_proj"][0].shape == (256, 256)


def test_free_pieces(setup):
    enc, x = setup
    t = torch.tensor([[1., -5., 2., 0.5], [3., 1., -4., 2.]])
    kept = free.keep_top(t, 0.5)
    assert kept.tolist() == [[0., -5., 2., 0.], [3., 0., -4., 0.]]
    assert torch.equal(free.keep_top(torch.tensor(2.0), 0.01), torch.tensor(2.0))
    ptm = enc.state_dict()
    fts = _finetuned(ptm)
    shared, locs, rescaling = free.build_vectors(ptm, fts)
    tvs = [free.task_vector(ptm, ft) for ft in fts]
    shared_means = [np.mean([float(v.abs().mean()) for v in s.values()]) for s in
                    [{k: (free.fft_filter(v, 0.7) if free._is_mat(k) and v.dim() == 2 else v) for k, v in tv.items()}
                     for tv in tvs]]
    expert_means = [np.mean([float(free.keep_top(v, 0.01).abs().mean()) for v in tv.values()]) for tv in tvs]
    assert np.allclose(rescaling, 2 * np.array(expert_means) / 0.01 / np.array(shared_means), rtol=1e-5)
    key = "model.visual.transformer.resblocks.0.attn.in_proj_weight"
    assert torch.allclose(shared[key], sum(free.fft_filter(tv[key], 0.7) for tv in tvs), atol=1e-6)
    model = free.FreeMerging(enc, fts)
    p = torch.tensor([[0.1, 0.8, 0.1], [0.7, 0.2, 0.1]])
    with torch.no_grad():
        out = model(x, p)
        assert torch.allclose(out[0], model.models[1](x[:1])[0], atol=1e-4)
        assert torch.allclose(out[1], model.models[0](x[1:])[0], atol=1e-4)
    ln = "model.visual.ln_post.weight"
    assert torch.equal(model.models[0].state_dict()[ln], ptm[ln])  # apply_to leaves non attn/mlp entries pretrained


def test_fft_filter_matches_official_masks():
    torch.manual_seed(0)
    w = torch.randn(12, 8)
    freq = torch.fft.fft2(w)
    H, W = w.shape
    keep = torch.zeros(H, W)
    for i in range(H):
        for j in range(W):
            d = ((j - W // 2) ** 2 + (i - H // 2) ** 2) ** 0.5
            keep[i, j] = float(d <= min(H, W) // 10) + float(min(H, W) // 10 <= d <= min(H, W) * 0.7)
    assert torch.allclose(free.fft_filter(w, 0.7), torch.fft.ifft2(freq * keep).real, atol=1e-5)


def test_mtl_finetune_updates_visual_only(setup):
    enc, _ = setup
    heads = [_Head(4) for _ in range(K)]
    data = [(torch.randn(2, 3, 224, 224), torch.tensor([0, 2]), torch.tensor([1, 3]))]

    class L(list):
        batch_size = 2
    state = static.mtl_finetune(enc, heads, L(data), steps=2, batch_size=2, lr=1e-3, warmup=1)
    ptm = enc.state_dict()
    assert not torch.equal(state["model.visual.conv1.weight"], ptm["model.visual.conv1.weight"])
    assert all(torch.equal(state[k], ptm[k]) for k in ptm if not k.startswith("model.visual."))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
