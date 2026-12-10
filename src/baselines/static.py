"""Static baselines that need data: Fisher Merging, RegMean and Traditional MTL.

Fisher Merging and RegMean follow FusionBench (`fisher_merging/clip_fisher_merging.py`,
`regmean/clip_regmean.py`, with the defaults of `config/method/fisher_merging/clip_fisher_merging.yaml`
and `config/method/regmean/clip_regmean.yaml`).  Traditional MTL fine-tunes the pretrained encoder
jointly on all tasks with the recipe of task_vectors `src/finetune.py`.  Every function reads only
D_fit through the loaders it is given.
"""
import math

import torch
from torch.nn import functional as F
from tqdm import tqdm

from .modules import infinite, linear_modules, load_state, to_explicit


# ---------------------------------------------------------------------------------------------
# Fisher Merging (Matena & Raffel, 2022)


def fisher_weights(encoder, head, batches, num_examples=256, device='cpu'):
    """Diagonal Fisher of `encoder` + `head` on unlabeled images, as FusionBench computes it.

    The labels are integrated out under the model's own prediction: per batch the gradient of
    sum_{i,c} sqrt(p_ic).detach() log p_ic is squared, the squares are summed over batches and
    divided by the number of examples.  Returns {parameter name: Fisher} on the CPU."""
    encoder = encoder.to(device).eval()
    head = head.to(device).eval()
    names = [n for n, p in encoder.named_parameters() if n.startswith('model.visual.')]
    params = dict(encoder.named_parameters())
    for n, p in params.items():
        p.requires_grad_(n in names)
    fisher, seen = {}, 0
    while seen < num_examples:
        x = next(batches)[0].to(device)
        logits = head(encoder(x))
        probs = logits.softmax(-1).detach()
        loss = (probs.sqrt() * logits.log_softmax(-1)).sum()
        encoder.zero_grad()
        loss.backward()
        for n in names:
            g = params[n].grad
            if g is not None:
                fisher[n] = fisher.get(n, 0) + g.detach().pow(2).cpu()
        seen += x.shape[0]
    return {n: f / seen for n, f in fisher.items()}


def fisher_merge(ptm_encoder, fts, heads, fit_loaders, num_examples=256, min_weight=1e-6, normalize=True,
                 device='cpu', log=None):
    """Fisher-weighted average of the K fine-tuned encoders (FusionBench `merging_with_fisher_weights`).

    merged = sum_k a_k (F_k + m) theta_k / sum_k a_k (F_k + m), with a_k = 1 / (||F_k|| + m) when
    `normalize` (the common factor of FusionBench's normalised coefficients cancels).  Parameters
    without a gradient (the unused text-tower leftovers) are averaged."""
    num, den = {}, {}
    for k, ft in enumerate(tqdm(fts, desc='Fisher')):
        enc = load_state(ptm_encoder, ft)
        F_k = fisher_weights(enc, heads[k], infinite(fit_loaders[k]), num_examples, device)
        norm = math.sqrt(sum(float(f.pow(2).sum()) for f in F_k.values()))
        a = (1.0 / len(fts)) / (norm + min_weight) if normalize else 1.0 / len(fts)
        for n, f in F_k.items():
            w = a * (f + min_weight)
            num[n] = num.get(n, 0) + w * ft[n].float()
            den[n] = den.get(n, 0) + w
        if log is not None:
            log.info(f'fisher: task {k} done, ||F|| = {norm:.3e}')
        del enc, F_k
    merged = {}
    for key, v in ptm_encoder.state_dict().items():
        if key in num:
            merged[key] = (num[key] / den[key]).to(v.dtype)
        elif v.is_floating_point():
            merged[key] = sum(ft[key] for ft in fts) / len(fts)
        else:
            merged[key] = v.clone()
    return merged


# ---------------------------------------------------------------------------------------------
# RegMean (Jin et al., 2023)


def _param_of(module_name):
    """State-dict name of the weight of an explicit-encoder Linear module."""
    if module_name.endswith('.attn.qkv'):
        return module_name[:-len('qkv')] + 'in_proj_weight'
    return module_name + '.weight'


@torch.no_grad()
def regmean_grams(encoder, batches, num_examples=256, device='cpu'):
    """{Linear module name: (X^T X / #tokens, weight)} of an explicit encoder on unlabeled images."""
    enc = to_explicit(encoder).to(device).eval()
    mods = linear_modules(enc)
    gram, count, hooks = {}, {}, []

    def make_hook(name):
        def hook(module, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1]).double()
            xtx = x.T @ x
            n = count.get(name, 0)
            gram[name] = xtx / x.shape[0] if n == 0 else (gram[name] * n + xtx) / (n + x.shape[0])
            count[name] = n + x.shape[0]
        return hook

    for name, m in mods.items():
        hooks.append(m.register_forward_pre_hook(make_hook(name)))
    seen = 0
    while seen < num_examples:
        x = next(batches)[0].to(device)
        enc(x)
        seen += x.shape[0]
    for h in hooks:
        h.remove()
    return {name: (gram[name], mods[name].weight.detach().double()) for name in mods}


@torch.no_grad()
def regmean_merge(ptm_encoder, fts, fit_loaders, num_examples=256, reduce_non_diagonal_ratio=0.95,
                  device='cpu', log=None):
    """RegMean: for every Linear W = (sum_k G_k)^-1 sum_k G_k W_k^T, with G_k the input Gram of
    model k on its task's D_fit and its off-diagonal entries scaled by `reduce_non_diagonal_ratio`.
    The fused in_proj (q, k and v share one input, hence one Gram) is solved as one block.
    Every other parameter is averaged (FusionBench `merging_with_regmean_weights`)."""
    sum_g, sum_gw = {}, {}
    for k, ft in enumerate(tqdm(fts, desc='RegMean')):
        grams = regmean_grams(load_state(ptm_encoder, ft), infinite(fit_loaders[k]), num_examples, device)
        for name, (g, w) in grams.items():
            r = reduce_non_diagonal_ratio
            scale = torch.full_like(g, r)
            scale.diagonal().fill_(1.0)
            g = g * scale
            sum_g[name] = sum_g.get(name, 0) + g
            sum_gw[name] = sum_gw.get(name, 0) + g @ w.T
        if log is not None:
            log.info(f'regmean: task {k} done')
        del grams
    merged = {}
    for key, v in ptm_encoder.state_dict().items():
        merged[key] = sum(ft[key] for ft in fts) / len(fts) if v.is_floating_point() else v.clone()
    for name in sum_g:
        w = torch.linalg.solve(sum_g[name], sum_gw[name]).T
        key = _param_of(name)
        merged[key] = w.to(merged[key].dtype).cpu()
    return merged


# ---------------------------------------------------------------------------------------------
# Traditional multi-task learning


def cosine_lr(optimizer, base_lr, warmup, steps):
    """task_vectors `src/utils.py` cosine schedule with linear warm-up."""
    def adjust(step):
        if step < warmup:
            lr = base_lr * (step + 1) / warmup
        else:
            lr = 0.5 * (1 + math.cos(math.pi * (step - warmup) / (steps - warmup))) * base_lr
        for g in optimizer.param_groups:
            g['lr'] = lr
    return adjust


def mtl_finetune(ptm_encoder, heads, loader, steps=2000, batch_size=128, lr=1e-5, wd=0.1, warmup=500,
                 device='cpu', log=None):
    """Fine-tune all image-tower parameters on the pooled labeled D_fit of every task.

    Each sample is scored by the frozen zero-shot head of its own task (cross-entropy), as task_vectors
    fine-tunes one task.  AdamW, cosine schedule with warm-up, gradient clipping at 1; `loader`
    yields micro-batches (image, task, label) whose size divides `batch_size`."""
    enc = load_state(ptm_encoder, ptm_encoder.state_dict()).to(device).train()
    heads = [h.to(device).eval().requires_grad_(False) for h in heads]
    params = [p for n, p in enc.named_parameters() if n.startswith('model.visual.')]
    for n, p in enc.named_parameters():
        p.requires_grad_(n.startswith('model.visual.'))
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    schedule = cosine_lr(optimizer, lr, warmup, steps)
    batches = infinite(loader)
    micro = loader.batch_size
    assert batch_size % micro == 0, (batch_size, micro)
    bar = tqdm(range(steps), desc='MTL')
    for step in bar:
        schedule(step)
        optimizer.zero_grad()
        total = 0.
        for _ in range(batch_size // micro):
            x, t, y = next(batches)
            x, t, y = x.to(device), t.to(device), y.to(device)
            h = enc(x)
            loss = 0.
            for k in t.unique().tolist():
                sel = t == k
                loss = loss + F.cross_entropy(heads[k](h[sel]), y[sel], reduction='sum')
            loss = loss / batch_size
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        bar.set_postfix(loss=f'{total:.4f}')
        if log is not None and (step % 100 == 0 or step == steps - 1):
            log.info(f'mtl step {step + 1}/{steps}: loss {total:.4f}')
    enc.eval()
    return {k: v.detach().cpu() for k, v in enc.state_dict().items()}
