"""WEMoE (Tang et al., ICML 2024) and E-WEMoE (Shen et al., 2024), ported from FusionBench.

Sources: `fusion_bench/models/we_moe.py`, `method/we_moe/{we_moe,clip_we_moe}.py`,
`models/sparse_we_moe.py`, `method/sparse_we_moe/sparse_clip_we_moe.py`, with the defaults of
`config/method/wemoe/{weight_ensembling_moe,sparse_weight_ensembling_moe}.yaml`.

* All parameters outside the MLPs are Task-Arithmetic merged with lambda = init_lambda (0.3).
* Every block's MLP becomes W(x) = W_0 + sum_k lambda_k(x) tau_k (W_0 pretrained, tau_k = W_k - W_0),
  with lambda(x) = router(hidden states), averaged over tokens.  The router is a 2-hidden-layer
  MLP initialised so that lambda = init_lambda (i.e. Task Arithmetic).
* E-WEMoE prunes each task-vector tensor to its top (1 - tv_prune_ratio) magnitudes and shares
  one router across all layers.
* The routers are trained by entropy minimisation on unlabeled batches of every task (test-time
  adaptation; here on D_fit), with the batch-averaged routing weights (`batch_reduce`), and the
  model is then used sample-wise, as FusionBench sets `batch_reduce = False` after adaptation.
"""
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from static_merge import task_arithmetic

from .modules import blocks, entropy, infinite, load_state


class Depth2Gate(nn.Module):
    def __init__(self, hidden, K, init_lambda):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(hidden, hidden), nn.Linear(hidden, K)
        nn.init.normal_(self.fc1.weight, std=0.01)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.01)
        nn.init.constant_(self.fc2.bias, init_lambda)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def magnitude_prune(w, ratio):
    """FusionBench `_magnitude_prune`: zero the entries whose |w| is not above the `ratio` quantile."""
    if ratio <= 0:
        return w
    a = w.abs().float()
    return w * (a > torch.quantile(a.flatten(), ratio))


def _apply(x, w, b):
    """x (B, L, in) with weights w (1 or B, out, in) and biases b (1 or B, out)."""
    return torch.matmul(x, w.transpose(1, 2)) + b.unsqueeze(1)


class WeightEnsemblingMLP(nn.Module):
    """open_clip MLP (c_fc -> activation -> c_proj) with per-input merged weights."""

    def __init__(self, mlp, task_mlps, router, batch_first, prune_ratio=0.0):
        super().__init__()
        self.router, self.batch_first, self.batch_reduce = router, batch_first, True
        self.act = mlp.gelu
        self.names = ['c_fc.weight', 'c_fc.bias', 'c_proj.weight', 'c_proj.bias']
        base = dict(mlp.named_parameters())
        for i, n in enumerate(self.names):
            w0 = base[n].detach().float()
            tv = torch.stack([magnitude_prune(t[n].detach().float() - w0, prune_ratio) for t in task_mlps])
            self.register_buffer(f'w0_{i}', w0)
            self.register_buffer(f'tv_{i}', tv)  # (K, ...)

    def merged(self, lam):
        """lam (n, K) -> [W_0 + sum_k lam_k tau_k for each of the four tensors], each (n, ...)."""
        out = []
        for i in range(4):
            w0, tv = getattr(self, f'w0_{i}'), getattr(self, f'tv_{i}')
            out.append(w0.unsqueeze(0) + (lam @ tv.flatten(1)).view(lam.shape[0], *w0.shape))
        return out

    def forward(self, x):
        xb = x if self.batch_first else x.transpose(0, 1)
        lam = self.router(xb).mean(dim=1)                  # (B, K): token average, per sample
        if self.batch_reduce:
            lam = lam.mean(dim=0, keepdim=True)
        w_fc, b_fc, w_proj, b_proj = self.merged(lam.to(xb.dtype))
        h = _apply(self.act(_apply(xb, w_fc, b_fc)), w_proj, b_proj)
        return h if self.batch_first else h.transpose(0, 1)


def build(ptm_encoder, fts, init_lambda=0.3, shared_gate=False, prune_ratio=0.0):
    """The upscaled encoder: Task Arithmetic outside the MLPs, a WeightEnsemblingMLP in every block."""
    ptm = ptm_encoder.state_dict()
    enc = load_state(ptm_encoder, task_arithmetic(ptm, fts, init_lambda))
    pre_blocks = blocks(ptm_encoder)
    batch_first = getattr(pre_blocks[0].attn, 'batch_first', False)
    D = pre_blocks[0].mlp.c_fc.in_features
    shared = Depth2Gate(D, len(fts), init_lambda) if shared_gate else None
    for i, blk in enumerate(blocks(enc)):
        router = shared if shared_gate else Depth2Gate(D, len(fts), init_lambda)
        prefix = f'model.visual.transformer.resblocks.{i}.mlp.'
        task_mlps = [{n: ft[prefix + n] for n in ['c_fc.weight', 'c_fc.bias', 'c_proj.weight', 'c_proj.bias']}
                     for ft in fts]
        blk.mlp = WeightEnsemblingMLP(pre_blocks[i].mlp, task_mlps, router, batch_first, prune_ratio)
    enc.requires_grad_(False)
    for m in enc.modules():
        if isinstance(m, Depth2Gate):
            m.requires_grad_(True)
    return enc


def set_batch_reduce(enc, value):
    for m in enc.modules():
        if isinstance(m, WeightEnsemblingMLP):
            m.batch_reduce = value


def test_time_adaptation(enc, heads, fit_loaders, steps=1000, lr=1e-4, device='cpu', log=None):
    """Adam on the router parameters; each step adds the entropy of every task's batch (head k)."""
    enc = enc.to(device).train()
    heads = [h.to(device).eval() for h in heads]
    set_batch_reduce(enc, True)
    params = list({id(p): p for p in enc.parameters() if p.requires_grad}.values())
    optimizer = torch.optim.Adam(params, lr=lr)
    its = [infinite(ld) for ld in fit_loaders]
    bar = tqdm(range(steps), desc='WEMoE TTA')
    for step in bar:
        optimizer.zero_grad()
        total = 0.
        for k, it in enumerate(its):
            x = next(it)[0].to(device)
            loss = entropy(heads[k](enc(x))).mean()
            loss.backward()  # gradients of the task losses add up, as a summed loss would
            total += loss.item()
        optimizer.step()
        bar.set_postfix(entropy=f'{total:.4f}')
        if log is not None and (step % 100 == 0 or step == steps - 1):
            log.info(f'wemoe step {step + 1}/{steps}: entropy {total:.4f}')
    enc.eval()
    set_batch_reduce(enc, False)  # sample-wise routing at inference
    return enc
