"""The eight task test sets from a Hugging Face datasets cache, read straight from its Arrow files.

The cache is the one written by Mixture_of_Weights' main_mow_merge_hf.py (`load_dataset(repo, config,
split='test', cache_dir=...)`):

    <root>/<owner>___<name>/<config>/0.0.0/<hash>/<name>-test[-0000i-of-0000n].arrow

The files are memory-mapped with pyarrow instead of going through `datasets.load_dataset`, which
would need write access to the cache for its lock files and whose package name is shadowed by
src/datasets/.  The labels are the ClassLabel ids, which follow the class order of the
task_vectors heads.
"""
import glob
import io
import os

import numpy as np
import pyarrow as pa
import torch
from PIL import Image

HF_DATASETS = {  # task: (cache directory, config); repos as in main_mow_merge_hf.py
    'SUN397': ('tanganke___sun397', 'default'),
    'Cars': ('tanganke___stanford_cars', 'default'),
    'RESISC45': ('tanganke___resisc45', 'default'),
    'EuroSAT': ('tanganke___eurosat', 'default'),
    'SVHN': ('ufldl-stanford___svhn', 'cropped_digits'),
    'GTSRB': ('tanganke___gtsrb', 'default'),
    'MNIST': ('ylecun___mnist', 'mnist'),
    'DTD': ('tanganke___dtd', 'default'),
}

EXPECTED_TEST_COUNTS = {
    'SUN397': 19850, 'Cars': 8041, 'RESISC45': 6300, 'EuroSAT': 2700,
    'SVHN': 26032, 'GTSRB': 12630, 'MNIST': 10000, 'DTD': 1880,
}


def find_test_files(root, task):
    """The Arrow shards of the test split of `task`, in shard order."""
    name, cfg = HF_DATASETS[task]
    files = sorted(glob.glob(os.path.join(root, name, cfg, '*', '*', '*-test.arrow'))
                   + glob.glob(os.path.join(root, name, cfg, '*', '*', '*-test-*-of-*.arrow')))
    if not files:
        raise FileNotFoundError(f'no test split of {task} under {os.path.join(root, name, cfg)}; '
                                'set --hf-root to the datasets cache of Mixture_of_Weights')
    return files


def _read(files):
    return pa.concat_tables([pa.ipc.open_stream(pa.memory_map(f, 'r')).read_all() for f in files])


class HFArrowDataset(torch.utils.data.Dataset):
    """(transform(image), label) rows of HF Arrow files with an `image` (Image) and a `label` column."""

    def __init__(self, files, transform):
        self.files, self.transform = list(files), transform
        self._table = _read(self.files)
        self.labels = self._table.column('label').to_numpy().astype(np.int64)

    def __getstate__(self):  # DataLoader workers re-open the memory map instead of pickling the table
        return {**self.__dict__, '_table': None}

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        if self._table is None:
            self._table = _read(self.files)
        image = self._table.column('image')[i].as_py()
        image = Image.open(io.BytesIO(image['bytes']) if image['bytes'] is not None else image['path'])
        return self.transform(image.convert('RGB')), int(self.labels[i])


def load_test_datasets(tasks, preprocess, root):
    datasets = []
    for t in tasks:
        ds = HFArrowDataset(find_test_files(root, t), preprocess)
        if len(ds) != EXPECTED_TEST_COUNTS[t]:
            raise RuntimeError(f'{t}: {len(ds)} test samples in {root}, expected {EXPECTED_TEST_COUNTS[t]}')
        datasets.append(ds)
    return datasets
