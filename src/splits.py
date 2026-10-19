"""D_fit / D_cal / D_test split of the pooled task data (spec Sec. 1.1, Eq. 8)."""
import numpy as np
import torch

FIT, CAL, TEST = 0, 1, 2
CAL_RULES = ['half', 'eq8']


def cal_sizes(task, role, K, rule='half'):
    """Calibration size n_k of each task, from the non-fit samples N_k - |U_k| of task k.

    'half' (pilot spec): n_k = floor((N_k - |U_k|) / 2).
    'eq8':  n_k = floor(floor((N - |D_fit|) / 2) * (N_k - |U_k|) / (N - |D_fit|)).  Eq. (8).
    """
    rest = role != FIT
    left = [int((rest & (task == k)).sum()) for k in range(K)]
    if rule == 'half':
        return [n // 2 for n in left]
    assert rule == 'eq8', rule
    R = int(rest.sum())
    return [(R // 2) * n // R for n in left]


def draw_cal(task, role, K, rng, rule='half'):
    """Mark n_k uniformly drawn non-fit samples of each task as CAL; the others become TEST."""
    role = np.where(role == FIT, FIT, TEST)
    for k, n_k in enumerate(cal_sizes(task, role, K, rule)):
        role[rng.choice(np.flatnonzero((role == TEST) & (task == k)), n_k, replace=False)] = CAL
    return role


def make_split(sizes, seed=0, limit_per_task=None, rule='half'):
    """Pool the K tasks (`sizes[k]` samples each) and split them.

    D_fit is floor(N / 10) samples drawn uniformly from the pool; D_cal^(k) is n_k samples drawn
    from what is left of task k (see `cal_sizes` for `rule`); the rest is D_test.  Returns arrays
    over the pool: `task`, `local` (index inside the task's dataset) and `role` (FIT / CAL / TEST).
    `limit_per_task` first subsamples each task (for smoke runs).
    """
    rng = np.random.default_rng(seed)
    task, local = [], []
    for k, n in enumerate(sizes):
        idx = np.arange(n)
        if limit_per_task is not None and n > limit_per_task:
            idx = np.sort(rng.choice(n, limit_per_task, replace=False))
        task.append(np.full(len(idx), k))
        local.append(idx)
    task, local = np.concatenate(task), np.concatenate(local)
    N = len(task)
    role = np.full(N, TEST)
    role[rng.choice(N, N // 10, replace=False)] = FIT
    return dict(task=task, local=local, role=draw_cal(task, role, len(sizes), rng, rule))


class PooledDataset(torch.utils.data.Dataset):
    """Rows (task, local) of the pool, served from the K task datasets as (image, task, label)."""

    def __init__(self, datasets, task, local):
        self.datasets, self.task, self.local = datasets, np.asarray(task), np.asarray(local)

    def __len__(self):
        return len(self.task)

    def __getitem__(self, i):
        k = int(self.task[i])
        item = self.datasets[k][int(self.local[i])]
        return item[0], k, int(item[1])
