"""Checks of Alg. A2 (uncertainty-aware gate training). Run: python tests/test_gating_unc.py (or pytest)."""
import os
import sys

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from conformal import split_quantile  # noqa: E402
from gating import StratifiedBatchSampler, soft_weighted_quantile, train_gate_unc, uncertainty_loss  # noqa: E402


def soft_cdf(t, s, w, h):
    """F_h(t) of Eq. (9)."""
    return (w * torch.sigmoid((t - s) / h)).sum(-1)


def hard_weighted_quantile(s, w, alpha):
    """inf{t : sum_j w_j 1{s_j <= t} >= 1 - alpha}."""
    order = np.argsort(s)
    cum = np.cumsum(w[order])
    return s[order][np.argmax(cum >= 1 - alpha - 1e-12)]


def test_soft_quantile_solves_its_equation():
    g = torch.Generator().manual_seed(0)
    s = torch.rand(6, 30, generator=g, dtype=torch.float64)
    w = torch.rand(6, 30, generator=g, dtype=torch.float64)
    w = w / w.sum(1, keepdim=True)
    for alpha in [0.05, 0.1, 0.5]:
        for h in [1e-3, 0.05, 1.0]:
            Q = soft_weighted_quantile(s, w, alpha, h)
            assert torch.allclose(soft_cdf(Q.unsqueeze(-1), s, w, h), torch.full((6,), 1 - alpha, dtype=s.dtype),
                                  atol=1e-9)


def test_soft_quantile_tends_to_the_hard_one():
    rng = np.random.default_rng(1)
    for n in [11, 50, 200]:
        s = rng.uniform(size=n)
        w = rng.uniform(size=n)
        w = w / w.sum()
        for alpha in [0.1, 0.3]:
            Q = soft_weighted_quantile(torch.tensor(s), torch.tensor(w), alpha, 1e-6).item()
            assert abs(Q - hard_weighted_quantile(s, w, alpha)) < 1e-4
            # uniform weights with one extra point at score 1 (the anchor): split-CP quantile of the rest
            s_cal = np.sort(s)
            s_all = torch.tensor(np.append(s_cal, 1.0))
            Q = soft_weighted_quantile(s_all, torch.full((n + 1,), 1 / (n + 1), dtype=torch.float64), alpha, 1e-6)
            assert abs(Q.item() - min(split_quantile(s_cal, alpha), 1.0)) < 1e-4


def test_soft_quantile_gradient_is_implicit():
    g = torch.Generator().manual_seed(2)
    s = torch.rand(25, generator=g, dtype=torch.float64).requires_grad_()
    w = torch.rand(25, generator=g, dtype=torch.float64)
    w = (w / w.sum()).requires_grad_()
    alpha, h = 0.1, 0.05
    Q = soft_weighted_quantile(s, w.detach(), alpha, h)
    Q.backward()
    assert w.grad is None                                      # sg(w): nothing reaches the weights
    sig = torch.sigmoid((Q.detach() - s.detach()) / h)
    d = w.detach() * sig * (1 - sig)
    assert torch.allclose(s.grad, d / d.sum(), atol=1e-8)       # implicit-function theorem
    fd = torch.empty(25, dtype=torch.float64)                   # finite differences
    for j in range(25):
        e = torch.zeros(25, dtype=torch.float64)
        e[j] = 1e-6
        fd[j] = (soft_weighted_quantile(s.detach() + e, w.detach(), alpha, h)
                 - soft_weighted_quantile(s.detach() - e, w.detach(), alpha, h)) / 2e-6
    assert torch.allclose(s.grad, fd, atol=1e-6)


def literal_uncertainty_loss(p, task, K, tau, eps, alpha, h, draws):
    """Alg. A2 lines 9-24 written as in the spec, one anchor at a time, with the given draws."""
    p_eps = (1 - eps) * p + eps / K
    loss = 0.
    for k in range(K):
        I_k = [j for j in range(len(task)) if task[j] == k]
        anc, L = draws[k]
        R_k = [I_k[a] for a in anc.tolist()]
        Q_sum = 0.
        for r, i in enumerate(R_k):
            L_i = L[r]
            J = [j for j in I_k if j != i]
            ell = {j: sum(L_i[a] * torch.log(p_eps[j, a]) for a in range(K)) for j in I_k}
            z = torch.logsumexp(torch.stack([ell[j] for j in I_k]), 0)
            w_bar = {j: torch.exp(ell[j] - z).detach() for j in I_k}
            s = torch.stack([1 - p[j, k] for j in J] + [torch.ones((), dtype=p.dtype)])
            w = torch.stack([w_bar[j] for j in J] + [w_bar[i]])
            Q_sum = Q_sum + soft_weighted_quantile(s, w, alpha, h)
        loss = loss + Q_sum / (K * len(R_k))
    return loss


@pytest.mark.parametrize("tau,n_anchors", [(1, None), (5, None), (3, 2)])
def test_uncertainty_loss_matches_literal(tau, n_anchors):
    torch.manual_seed(3)
    K, per_task, eps, alpha, h = 3, 6, 0.2, 0.1, 0.05
    task = torch.arange(K).repeat_interleave(per_task)[torch.randperm(K * per_task)]
    logits = torch.randn(K * per_task, K, dtype=torch.float64, requires_grad=True)
    p = logits.softmax(1)
    loss, draws = uncertainty_loss(p, task, K, tau, eps, alpha, h, n_anchors)
    for anc, L in draws:
        assert len(anc) == (n_anchors or per_task) and (L.sum(1) == tau).all()
    ref = literal_uncertainty_loss(p, task.tolist(), K, tau, eps, alpha, h, draws)
    assert torch.isfinite(loss) and torch.allclose(loss, ref)
    g, = torch.autograd.grad(loss, logits, retain_graph=True)
    g_ref, = torch.autograd.grad(ref, logits)
    assert g.abs().sum() > 0 and torch.allclose(g, g_ref)
    again, _ = uncertainty_loss(p, task, K, tau, eps, alpha, h, draws=draws)  # same draws, same loss
    assert torch.equal(again, loss)


def test_uncertainty_loss_needs_two_per_task():
    p = torch.full((3, 2), 0.5)
    with pytest.raises(AssertionError):
        uncertainty_loss(p, torch.tensor([0, 0, 1]), 2, 1, 0.1, 0.1, 0.05)


def test_stratified_sampler():
    task = np.repeat([0, 1, 2], [12, 40, 7])
    sampler = StratifiedBatchSampler(task, per_task=4, steps=30, seed=0)
    batches = list(sampler)
    assert len(batches) == 30
    for b in batches:
        counts = np.bincount(task[b], minlength=3)
        assert counts.tolist() == [4, 4, 4] and len(set(b)) == len(b)
    first = np.concatenate(batches[:3])                         # task 0 (12 = 3 x 4) seen exactly once
    assert sorted(first[task[first] == 0].tolist()) == list(range(12))
    with pytest.raises(AssertionError):
        StratifiedBatchSampler(np.array([0, 0, 1]), per_task=4, steps=1)


class ToyData(torch.utils.data.Dataset):
    def __init__(self, x, k):
        self.x, self.k = x, k

    def __len__(self):
        return len(self.k)

    def __getitem__(self, i):
        return self.x[i], int(self.k[i]), 0


def toy_data(K=3, n=300, seed=4):
    g = torch.Generator().manual_seed(seed)
    k = torch.randint(K, (n,), generator=g)
    x = torch.randn(n, 5, generator=g) + 2 * nn.functional.one_hot(k, 5).float()
    return ToyData(x, k), k.numpy()


@pytest.mark.parametrize("lam", [0.0, 1.0])
def test_train_gate_unc_learns_and_freezes(lam):
    torch.manual_seed(5)
    K = 3
    ds, k = toy_data(K)
    gate = nn.Linear(5, K)
    with torch.no_grad():
        before = nn.functional.cross_entropy(gate(ds.x), ds.k).item()
    train_gate_unc(gate, ds, k, K, alpha=0.1, tau=2, eps=0.2, lam_unc=lam, h=0.05, epochs=20,
                   per_task=8, lr=1e-2)
    with torch.no_grad():
        after = nn.functional.cross_entropy(gate(ds.x), ds.k).item()
        acc = (gate(ds.x).argmax(1) == ds.k).float().mean().item()
    assert after < before and acc > 0.8
    assert not any(p.requires_grad for p in gate.parameters()) and not gate.training


def test_uncertainty_term_lowers_the_quantile():
    """At equal steps, adding lambda_unc L_unc gives a lower L_unc than CE alone."""
    K = 3
    ds, k = toy_data(K)
    res = {}
    for lam in [0.0, 5.0]:
        torch.manual_seed(6)
        gate = nn.Linear(5, K)
        train_gate_unc(gate, ds, k, K, alpha=0.1, tau=1, eps=0.2, lam_unc=lam, h=0.05, epochs=5,
                       per_task=16, lr=1e-2, seed=0)
        torch.manual_seed(7)
        res[lam] = np.mean([uncertainty_loss(gate(ds.x).softmax(1), ds.k, K, 1, 0.2, 0.1, 0.05)[0].item()
                            for _ in range(20)])
    assert res[5.0] < res[0.0]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
