"""FREE-Merging (Zheng & Wang, ICCV 2025), ported from the official ViT code
(github.com/Zhengsh123/FREE-Merging, `merge_vit/src/{main_merging,task_vectors,utils,eval}.py`,
`merge_vit/config/ViT-B-32_8_FREE.yaml`: filter_ratio 0.7, top_k_keep 0.01, top_k_remove 0,
scaling_coef 0.5, with_align False).  The code reads the same task_vectors checkpoints as MoW.

* FR-Merging backbone: each task vector's attention/MLP weight matrices are filtered in the 2-D
  Fourier domain (`TaskVectorFFT`), then summed (`TaskVectorABC.__add__`).
* Lightweight experts: every task vector keeps its top 1% entries per row (`TaskVectorMiddleKeep`)
  and is rescaled by `cal_rescaling`.
* At inference a router picks one task per image; that task's expert is combined with the scaled
  backbone (`sum_two`) and applied to the pretrained weights (`apply_to`).  The official router
  checkpoint is not released; the shared task gate of this repository plays its role.

The key filters of the official code (which tensors are summed, scaled or applied) are kept as is.
"""
import numpy as np
import torch

from .modules import load_state


def _is_mat(key):
    return 'weight' in key and ('attn' in key or 'mlp' in key)


def fft_filter(weight, filter_ratio):
    """`TaskVectorFFT.cal_low_and_high_fft_for_tensor`: band-pass + 'high' parts of a 2-D tensor."""
    freq = torch.fft.fft2(weight.float())
    H, W = freq.shape
    low_radius, high_radius = min(H, W) // 10, min(H, W) * filter_ratio
    Y, X = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    dist = torch.sqrt((X - W // 2) ** 2 + (Y - H // 2) ** 2)
    high_mask = (dist <= low_radius).float()
    band_mask = ((dist >= low_radius) & (dist <= high_radius)).float()
    return torch.fft.ifft2(freq * band_mask).real + torch.fft.ifft2(freq * high_mask).real


def keep_top(t, keep):
    """`mask_keep_top`: keep the int(last_dim * keep) largest |entries| of every last-axis row."""
    if t.dim() == 0:
        return t
    n = int(t.shape[-1] * keep)
    mask = torch.zeros_like(t)
    if n > 0:
        mask.scatter_(t.dim() - 1, torch.topk(t.abs(), n).indices, 1.0)
    return mask * t


def task_vector(ptm, ft):
    return {k: ft[k] - v for k, v in ptm.items() if v.dtype not in (torch.int64, torch.uint8)}


def _layer_means(vec):
    return [float(v.abs().float().mean()) for v in vec.values()]


def build_vectors(ptm, fts, filter_ratio=0.7, top_k_keep=0.01, scaling_coef=0.5):
    """(shared backbone vector, [location vector of each task]) as the official code builds them."""
    shared_vecs = []
    for ft in fts:
        tv = task_vector(ptm, ft)
        tv = {k: fft_filter(v, filter_ratio).to(v.dtype) if _is_mat(k) and v.dim() == 2 else v for k, v in tv.items()}
        shared_vecs.append(tv)
    # sum(shared_vectors): the attention/MLP weights add up, every other entry keeps the first vector's
    shared = {k: (sum(v[k] for v in shared_vecs) if _is_mat(k) else shared_vecs[0][k]) for k in shared_vecs[0]}
    experts = [{k: keep_top(v, top_k_keep) for k, v in task_vector(ptm, ft).items()} for ft in fts]
    # cal_rescaling
    row = np.array([np.mean(_layer_means(v)) for v in shared_vecs])
    expert_row = np.array([np.mean(_layer_means(e)) for e in experts]) / top_k_keep
    rescaling = expert_row * np.log10(top_k_keep) / (-(row / row.sum()) * row.sum())
    experts = [{k: (v * float(r) if _is_mat(k) else v) for k, v in e.items()} for e, r in zip(experts, rescaling)]
    # shared_vector * scaling_coef (only the attention/MLP weights are scaled), then sum_two
    scaled = {k: (v * scaling_coef if _is_mat(k) else v) for k, v in shared.items()}
    locations = []
    for e in experts:
        loc = {}
        for k, v in e.items():
            overlap = (v != 0) & (scaled[k] != 0)
            loc[k] = torch.where(overlap, v, v + scaled[k])
        locations.append(loc)
    return shared, locations, rescaling


def apply_to(ptm, vec, scaling_coef):
    """`TaskVectorABC.apply_to`: attention/MLP entries get theta_0 + c * vec, the rest stay pretrained."""
    return {k: (v + scaling_coef * vec[k] if ('attn' in k or 'mlp' in k) and k in vec else v.clone())
            for k, v in ptm.items()}


class FreeMerging(torch.nn.Module):
    """K task models; each image runs through the one its router (the gate's top task) selects."""

    def __init__(self, ptm_encoder, fts, filter_ratio=0.7, top_k_keep=0.01, scaling_coef=0.5, device='cpu'):
        super().__init__()
        ptm = ptm_encoder.state_dict()
        _, locations, self.rescaling = build_vectors(ptm, fts, filter_ratio, top_k_keep, scaling_coef)
        self.models = torch.nn.ModuleList(
            [load_state(ptm_encoder, apply_to(ptm, loc, scaling_coef)).eval() for loc in locations])
        self.requires_grad_(False)

    def forward(self, x, p):
        route = p.argmax(dim=1)
        out = None
        for k in route.unique().tolist():
            sel = route == k
            h = self.models[k](x[sel])
            if out is None:
                out = h.new_zeros(x.shape[0], h.shape[1])
            out[sel] = h
        return out
