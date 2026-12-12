"""Paths, command-line arguments and loaders shared by the main_*.py scripts."""
import json
import logging
import os
import sys
from types import SimpleNamespace

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # the fine-tuned checkpoints are pickles that refer to `src.modeling`

TASKS = ['SUN397', 'Cars', 'RESISC45', 'EuroSAT', 'SVHN', 'GTSRB', 'MNIST', 'DTD']

# the Hugging Face test sets and the checkpoints already downloaded by the sibling Mixture_of_Weights
# repository (on the server: /workspace/Mixture_of_Weights next to /workspace/MoW_CP)
MOW_ROOT = os.path.join(os.path.dirname(ROOT), 'Mixture_of_Weights')
HF_ROOT = os.path.join(MOW_ROOT, 'data', 'huggingface', 'datasets')
CKPT_ROOT = os.path.join(MOW_ROOT, 'checkpoints')


def default_device():
    if torch.cuda.is_available():
        return 'cuda:0'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


# MOW_TF32=1: TF32 matrix products, ~1.9x faster on ViT-L-14.  Against FP32 on 2048 test images (MoW m=5, seed 0):
# the same gate routes, and the same top class on >= 99.85 % of images for every head.  Off by default.
if os.environ.get('MOW_TF32') == '1':
    torch.set_float32_matmul_precision('high')


def add_common_args(ap):
    ap.add_argument('--run', default='default', help='name of the run directory under --out-root')
    ap.add_argument('--out-root', default=os.path.join(ROOT, 'outputs'))
    ap.add_argument('--data-source', default='hf', choices=['hf', 'folders'],
                    help='hf: the Hugging Face cache at --hf-root; folders: AdaMerging layout at --data-location')
    ap.add_argument('--hf-root', default=HF_ROOT, help='datasets cache written by main_mow_merge_hf.py')
    ap.add_argument('--data-location', default=os.path.join(ROOT, 'data'))
    ap.add_argument('--ckpt-root', default=CKPT_ROOT, help='holds <model>/zeroshot.pt, heads and <Task>/finetuned.pt')
    ap.add_argument('--device', default=default_device())
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--fit-workers', type=int, default=None,
                    help='workers of each of the K per-task fit loaders (default --num-workers); 0 for ViT-L-14, '
                         'where K x 4 workers forked from a ~25 GB process exhaust the RAM')
    return ap


def run_dir(a):
    path = os.path.join(a.out_root, a.run)
    os.makedirs(path, exist_ok=True)
    return path


def create_log(path, filename='log.txt'):
    logger = logging.getLogger(os.path.join(path, filename))
    logger.setLevel(logging.DEBUG)
    if not logger.handlers:
        logger.addHandler(logging.FileHandler(os.path.join(path, filename)))
        logger.addHandler(logging.StreamHandler())
    return logger


def mow_args(model, ckpt_root, data_location, device):
    """The argument namespace that the copied Mixture_of_Weights code (heads.py) expects."""
    return SimpleNamespace(model=model, save=os.path.join(ckpt_root, model), data_location=data_location,
                           device=device, openclip_cachedir=None, cache_dir=None)


def load_pretrained_encoder(ckpt_root, model):
    from utils import torch_load
    encoder = torch_load(os.path.join(ckpt_root, model, 'zeroshot.pt'))
    # the pickled train transform predates torchvision's `antialias` attribute, which newer versions read in
    # forward(); the transforms get PIL images, which are always antialiased, so None changes nothing
    from torchvision import transforms as T
    for name in ('train_preprocess', 'val_preprocess'):
        for t in getattr(getattr(encoder, name, None), 'transforms', []):
            if isinstance(t, (T.Resize, T.RandomResizedCrop)) and 'antialias' not in t.__dict__:
                t.antialias = None
    return encoder


def load_finetuned_state_dict(ckpt_root, model, task):
    from utils import torch_load
    return torch_load(os.path.join(ckpt_root, model, task, 'finetuned.pt')).state_dict()


def load_test_datasets(tasks, preprocess, a):
    """The K task test splits: the pool that D_fit, D_cal and D_test are drawn from."""
    if a.data_source == 'hf':
        import hf_data
        return hf_data.load_test_datasets(tasks, preprocess, a.hf_root)
    from datasets.registry import get_dataset
    return [get_dataset(t, preprocess, location=a.data_location).test_dataset for t in tasks]


def save_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)
