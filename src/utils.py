"""Helpers copied from Mixture_of_Weights/src/utils.py (MIT, see LICENSE.MoW).

Changes from the original: checkpoints are loaded with weights_only=False (they are pickled
modules), and Gating_Net / Gating_dataset are gone (replaced by gating.py and splits.py).
"""
import os
import re

import torch


def torch_save(model, save_path):
    if os.path.dirname(save_path) != '':
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.cpu(), save_path)


def torch_load(save_path, device=None):
    try:
        model = torch.load(save_path, map_location='cpu', weights_only=False)
    except (AttributeError, ModuleNotFoundError) as e:
        raise RuntimeError(
            f'Could not unpickle {save_path}: {e}. The task_vectors checkpoints were saved with '
            'open_clip_torch==2.0.2; install that version to load them.') from e
    if device is not None:
        model = model.to(device)
    return model


def get_params(models, filter=None, exclude=None):
    params = {}
    for model in models:
        n2p = model#{k: v for k,v in model.named_parameters()}
        merge_param_names = filter_params_to_merge([n for n in n2p], [exclude])
        for n in merge_param_names:
            if filter is None:
                if n not in params:
                    params[n] = []
                params[n].append(n2p[n])
            else:
                if len(filter) == 1:
                    if filter[0] in n:
                        if n not in params:
                            params[n] = []
                        params[n].append(n2p[n])
                else:
                    for f in filter:
                        if f in n:
                            if n not in params:
                                params[n] = []
                            params[n].append(n2p[n])
    return params

def filter_params_to_merge(param_names, exclude_param_regex):
    params_to_merge = []
    for name in param_names:
        if exclude_param_regex == [None]:
            valid = True
        else:
            valid = not any([re.match(patt, name) for patt in exclude_param_regex])
        if valid:
            params_to_merge.append(name)
    return params_to_merge

def compute_sim_params_concat(params, method, args):
    SIM = []
    if args.model =='ViT-L-14':
        num_block = 24
    else:
        num_block = 12
    for block in range(num_block):
        p = {}
        for n in params:
            if '.{}.'.format(block) in n:
                p[n] = params[n]
        cat = []
        for n in p:
            for i in range(len(p[n])):
                if len(cat) < i+1:
                    cat.append( torch.flatten(p[n][i]))
                else:
                    cat[i] = torch.concat([cat[i], torch.flatten(p[n][i])])

        sim = 0
        num = 0
        for i in range(len(cat)):
            for j in range(i + 1, len(cat)):
                num += 1
                if method == 'cossim':
                    sim += torch.cosine_similarity(cat[i], cat[j], dim=0)
                elif method == 'l1':
                    sim += 1 - torch.nn.L1Loss()(cat[i], cat[j])
                elif method == 'l2':
                    sim += 1 - torch.nn.MSELoss()(cat[i], cat[j])
                else:
                    raise ValueError('METHOD ERROR!')

        SIM.append(sim / num)
    return SIM

def sim_FFN_cat(models, params=['mlp.c'], metric='cossim', args=None):
    with torch.no_grad():
        param_ffn = get_params(models,params, exclude='.*attention.*')
        SIM = compute_sim_params_concat(param_ffn, metric, args)
    sorted_id = sorted(range(len(SIM)), key=lambda k: SIM[k], reverse=False)
    selected_param = {}
    for i in range(args.hyper_param_m):
        selected_id = sorted_id[i]
        for n in param_ffn:
            if '.{}.'.format(selected_id) in n:
                selected_param[n] = param_ffn[n]
    return SIM, selected_param, sorted_id


def sim_attn_cat(models, params=['lora'], metric='cossim', args=None):
    with torch.no_grad():
        param_ffn = get_params(models, params)
        sim = compute_sim_params_concat(param_ffn, metric, args)

    sorted_index = sorted(range(len(sim)), key=lambda k: sim[k], reverse=False)
    selected_param = {}
    for i in range(args.hyper_param_m):
        selected_id = sorted_index[i]
        for n in param_ffn:
            if '.{}.'.format(selected_id) in n:
                selected_param[n] = param_ffn[n]
    return sim, selected_param, sorted_index


def ln_embed_param(params):
    param_ln_embed = get_params(params, ['embed','ln_1', 'ln_2'])
    return param_ln_embed


def gating_merge_param(params, ratio):
    merged = {}
    ratio = ratio.to('cpu')
    for n in params:
        for i in range(len(params[n])):
            if n not in merged:
                merged[n] = params[n][i] * ratio[0, i]
            else:
                merged[n] += params[n][i] * ratio[0, i]
    return merged
