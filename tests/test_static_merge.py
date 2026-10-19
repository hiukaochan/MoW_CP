"""Checks of the static merges on a toy model. Run: python tests/test_static_merge.py (or pytest)."""
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import static_merge  # noqa: E402


def _toy(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(6, 8), nn.Tanh(), nn.Linear(8, 5))


def _state_dicts(K=3):
    ptm = _toy(0).state_dict()
    return ptm, [{k: v + 0.1 * torch.randn_like(v) for k, v in ptm.items()} for _ in range(K)]


def test_weight_average_and_task_arithmetic():
    ptm, fts = _state_dicts()
    wa, ta = static_merge.weight_average(ptm, fts), static_merge.task_arithmetic(ptm, fts, 1 / len(fts))
    for k in ptm:
        assert torch.allclose(wa[k], torch.stack([ft[k] for ft in fts]).mean(0), atol=1e-6)
        assert torch.allclose(ta[k], wa[k], atol=1e-6)  # coefficient 1/K is the average


def test_ties_one_task_is_trimmed_task_arithmetic():
    """One task: no sign conflicts, so TIES keeps the top-K% entries of the task vector, scaled."""
    ptm, fts = _state_dicts()
    merged = static_merge.ties(ptm, fts[:1], scaling_coef=0.3, K=50)
    assert set(merged) == set(ptm)
    delta = torch.cat([(merged[k] - ptm[k]).flatten() for k in ptm])
    tv = torch.cat([(fts[0][k] - ptm[k]).flatten() for k in ptm])
    kept = delta != 0
    assert torch.allclose(delta[kept], 0.3 * tv[kept], atol=1e-6)
    assert abs(kept.float().mean().item() - 0.5) < 0.02
    assert tv[kept].abs().min() >= tv[~kept].abs().max()


def test_adamerging_on_fit_batches():
    ptm, fts = _state_dicts()
    heads = [nn.Linear(5, 4) for _ in fts]
    loaders = [[(torch.randn(8, 6),)] * 2 for _ in fts]  # two batches per task, cycled
    for ties_trim in [False, True]:
        tvs = static_merge.task_vectors(ptm, fts, ties_trim=ties_trim, K=50)
        start = static_merge.adamerging(_toy(0), ptm, tvs, heads, loaders, steps=0)
        for k in ptm:  # before any step every lambda is the prior
            assert torch.allclose(start[k], ptm[k] + 0.3 * sum(tv[k] for tv in tvs), atol=1e-6)
        end = static_merge.adamerging(_toy(0), ptm, tvs, heads, loaders, steps=5, lr=1e-2)
        assert set(end) == set(ptm) and all(torch.isfinite(v).all() for v in end.values())
        assert any(not torch.allclose(start[k], end[k]) for k in ptm)


def test_authors_ckpt_layout():
    import tempfile
    model = _toy(1)
    params = [torch.randn_like(p) for p in model.parameters()]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "lw.pth")
        torch.save(params, path)
        merged = static_merge.authors_ckpt(model, path)
    for (n, _), p in zip(model.named_parameters(), params):
        assert torch.equal(merged[n], p)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
