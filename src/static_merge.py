"""Static merging M_static for the layers outside L_dyn (spec Eq. 5; Alg. A, lines 13-15).

Every function returns a full image-encoder state dict.  The default data-dependent M_static is
layer-wise AdaMerging++; experiment.pdf asks for plain AdaMerging, so this is a deliberate
deviation (`adamerging` remains available).  Both follow main_layer_wise_adamerging(pp).py with
one change required by the spec (Note 1): the coefficients are fitted on unlabeled D_fit batches
only, never on calibration or test data.  The data-free alternatives follow main_task_arithmetic.py
and main_ties_merging.py.
"""
import torch
from torch.func import functional_call
from tqdm import tqdm

from ties_merging_utils import (state_dict_to_vector, ties_merging, ties_merging_split,
                                vector_to_state_dict)

METHODS = ['adamergingpp', 'adamerging', 'task_arithmetic', 'ties', 'weight_average', 'authors_ckpt']
DATA_DEPENDENT = ['adamerging', 'adamergingpp']


def weight_average(ptm, fts):
    return {k: sum(ft[k] for ft in fts) / len(fts) if v.is_floating_point() else v.clone()
            for k, v in ptm.items()}


def task_arithmetic(ptm, fts, scaling_coef=0.3):
    return {k: v + scaling_coef * sum(ft[k] - v for ft in fts) if v.is_floating_point() else v.clone()
            for k, v in ptm.items()}


def _flat_task_vectors(ptm, fts):
    """(flat_ptm, tv) with tv[i] = flat(ft_i) - flat_ptm, filled row by row (no K-fold temporaries)."""
    flat_ptm = state_dict_to_vector(ptm, [])
    tv = torch.empty(len(fts), flat_ptm.numel(), dtype=flat_ptm.dtype)
    for i, ft in enumerate(fts):
        tv[i] = state_dict_to_vector(ft, [])
        tv[i] -= flat_ptm
    return flat_ptm, tv


def _ties_select_(tv, K):
    """TIES trim, sign election and disjoint selection of ties_merging_utils.ties_merging_split, in place.

    Same arithmetic as topk_values_mask / resolve_sign / disjoint_merge_split, but row by row: the
    original makes several (K tasks x all parameters) copies, about 11 GB each for ViT-L-14.  Entries it
    zeroes by a 0/1 product are zeroed here by assignment, so a -0.0 there is +0.0 here.
    """
    if K > 1:
        K /= 100
    d = tv.shape[1]
    k = d - int(d * K)                        # k-th smallest magnitude per row; keep |x| >= it
    for row in tv:
        mag = row.abs()
        row[mag < mag.kthvalue(k).values] = 0
        del mag
    sign = torch.sign(tv.sum(dim=0))
    sign[sign == 0] = torch.sign(sign.sum())  # resolve_zero_signs, 'majority'
    for row in tv:
        row.mul_(torch.where(sign > 0, row > 0, row < 0))
    return tv


def _views(vector, ptm):
    """vector_to_state_dict without the copies: views into `vector` in its (sorted-key) order."""
    out, i = {}, 0
    for key in sorted(ptm):
        n = ptm[key].numel()
        out[key] = vector[i:i + n].view_as(ptm[key])
        i += n
    return out


def ties(ptm, fts, scaling_coef=0.3, K=20, merge_func='dis-sum'):
    flat_ptm, tv_flat = _flat_task_vectors(ptm, fts)
    if merge_func.split('-')[-1] != 'sum':
        merged_tv = ties_merging(tv_flat, reset_thresh=K, merge_func=merge_func)
        return dict(vector_to_state_dict(flat_ptm + scaling_coef * merged_tv, ptm, remove_keys=[]))
    merged = flat_ptm.add_(_ties_select_(tv_flat, K).sum(dim=0), alpha=scaling_coef)
    del tv_flat
    return {k: v.clone() for k, v in _views(merged, ptm).items()}


def task_vectors(ptm, fts, ties_trim=False, K=20, merge_func='dis-sum'):
    """Per-task vectors as state dicts; `ties_trim` gives the TIES-processed ones (AdaMerging++)."""
    if not ties_trim:
        return [{k: ft[k] - v for k, v in ptm.items() if v.is_floating_point()} for ft in fts]
    _, tv_flat = _flat_task_vectors(ptm, fts)
    if merge_func.split('-')[-1] != 'sum':
        selected_entries, _ = ties_merging_split(tv_flat, reset_thresh=K, merge_func=merge_func)
        return [dict(vector_to_state_dict(v, ptm, remove_keys=[])) for v in selected_entries]
    _ties_select_(tv_flat, K)
    return [_views(row, ptm) for row in tv_flat]   # views: the K rows are the only copy


def softmax_entropy(x):
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def adamerging(encoder, ptm, tvs, heads, fit_loaders, steps=500, lr=1e-3, prior=0.3,
               device='cpu', merge_device='cpu', log=None, micro_batch=8):
    """Layer-wise AdaMerging: theta_l = ptm_l + sum_k lambda_{l,k} tv_{k,l}.

    The lambdas (one per parameter tensor and task, clamped to [0, 1]) minimise the entropy of
    head k on a batch of task-k images, summed over tasks.  `fit_loaders[k]` must iterate over
    U_k, the task-k part of D_fit.  `merge_device` is where the K+1 parameter copies are kept
    and combined ('cpu' as in the original code; the training device is faster if they fit).

    Each task is backpropagated to the merged weights only, in chunks of `micro_batch` images, and the
    summed gradient then goes through the merge once.  That is the gradient of the summed loss, with the
    activations of one chunk in memory, so ViT-L-14 and its K+1 copies fit on one 24 GB GPU.
    `tvs` is moved to `merge_device` in place, so the caller keeps no second copy.
    """
    names = [k for k, v in ptm.items() if v.is_floating_point()]
    base = {k: v.to(merge_device) for k, v in ptm.items()}
    for i in range(len(tvs)):
        tvs[i] = {k: tvs[i][k].to(merge_device) for k in names}
    lambdas_raw = torch.nn.Parameter(torch.full((len(names), len(tvs)), prior, device=merge_device))
    optimizer = torch.optim.Adam([lambdas_raw], lr=lr, betas=(0.9, 0.999), weight_decay=0.)

    def merged_params():
        lambdas = torch.clamp(lambdas_raw, min=0.0, max=1.0)
        params = dict(base)
        for j, k in enumerate(names):
            params[k] = base[k] + sum(lambdas[j, i] * tv[k] for i, tv in enumerate(tvs))
        return params

    encoder = encoder.to(device).eval()
    heads = [h.to(device) for h in heads]
    iters = [iter(loader) for loader in fit_loaders]
    bar = tqdm(range(steps), desc='AdaMerging')
    for step in bar:
        merged = merged_params()
        params = {k: v.detach().to(device).requires_grad_(v.requires_grad) for k, v in merged.items()}
        optimizer.zero_grad()
        total = 0.
        for i, loader in enumerate(fit_loaders):
            try:
                x = next(iters[i])[0]
            except StopIteration:
                iters[i] = iter(loader)
                x = next(iters[i])[0]
            for part in x.split(micro_batch):
                loss = softmax_entropy(heads[i](functional_call(encoder, params, (part.to(device),)))).sum() / len(x)
                loss.backward()
                total += loss.item()
        used = [k for k in names if params[k].grad is not None]
        torch.autograd.backward([merged[k] for k in used], [params[k].grad.to(merge_device) for k in used])
        del merged, params
        optimizer.step()
        bar.set_postfix(entropy=f'{total:.4f}')
        if log is not None and (step % 50 == 0 or step == steps - 1):
            log.info(f'adamerging step {step + 1}/{steps}: entropy {total:.4f}')
    with torch.no_grad():
        return {k: v.cpu() for k, v in merged_params().items()}


def authors_ckpt(encoder, path):
    """Mixture_of_Weights' precomputed AdaMerging++ parameters (a list in named_parameters order)."""
    params = torch.load(path, map_location='cpu', weights_only=False)
    names = [n for n, _ in encoder.named_parameters()]
    assert len(params) == len(names), (len(params), len(names))
    merged = {k: v.clone() for k, v in encoder.state_dict().items()}
    for n, p in zip(names, params):
        merged[n] = p.detach().cpu().clone()
    return merged
