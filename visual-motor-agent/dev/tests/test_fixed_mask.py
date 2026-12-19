"""Dense prediction, complementary learning and paused optimizer clocks."""
import copy
import numpy as np
import pytest
import torch
from torch.nn.utils import parameters_to_vector

import fixed_mask as M
from fixed_mask import C


def small():
    return C.L.Model(dict(C.MODEL, code=4, depth=2, d_model=16, layers=2, heads=2))


def test_partition(tmp_path):
    M.prepare(tmp_path)
    m = C.L.Model(C.MODEL)
    a, sha = M.load_mask(tmp_path, m)
    assert sha == M.MASK_HASH
    assert a.size == sum(p.numel() for p in m.parameters()) == 4_113_348
    assert a.sum() == (~a).sum() == 2_056_674
    assert (a | ~a).all() and not (a & ~a).any()
    np.testing.assert_array_equal(a, M.partition(a.size))
    with pytest.raises(FileExistsError):
        M.prepare(tmp_path)
    with (tmp_path / "mask.bin").open("r+b") as f:
        f.write(bytes([int(a[0]) ^ 1]))
    with pytest.raises(ValueError):
        M.load_mask(tmp_path, m)


@pytest.mark.parametrize("seed", [1, 2])
def test_world_link(seed):
    worlds = [d for d, n in C.plan(M.BLOCK, seed) if n >= 31]
    assert len(worlds) == 239938 and worlds[0] == seed-1
    assert [M.select("Split", d, i) for i, d in enumerate(worlds)] == worlds
    other = [M.select("Alternating", d, i) for i, d in enumerate(worlds)]
    assert other == [0, 1]*119969
    assert sorted(np.bincount(np.array(worlds)*2+other)) == [59984, 59984, 59985, 59985]


def test_dense_all_active():
    torch.manual_seed(3)
    model = small()
    ref = C.Trainer(copy.deepcopy(model), "Short", graph=False)
    tr = M.Trainer(model, np.ones(ref.average.live.numel(), dtype=bool), graph=False)
    for _ in range(3):
        batch = torch.randint(256, tr.batch.shape, dtype=torch.uint8)
        assert torch.equal(ref.step(batch), tr.step(batch, 0))
        assert torch.equal(ref.average.live, tr.live)


def test_dense_math_and_reload():
    torch.manual_seed(42)
    model = small()
    a = M.partition(sum(p.numel() for p in model.parameters()))
    tr = M.Trainer(model, a, graph=False)
    x = tr.live.double()
    v, w = torch.zeros_like(x), torch.zeros_like(x)
    clocks = [0, 0]
    for j, which in enumerate([1, 1, 0, 0, 1, 0, 1]):
        if j == 4:
            saved = copy.deepcopy(tr.training("test"))
            tr = M.Trainer(small(), a, graph=False)
            with pytest.raises(ValueError):
                tr.restore(saved, "wrong")
            tr.restore(saved, "test")
        frozen = tr.halves[1-which].signature()
        tr.step(torch.randint(256, tr.batch.shape, dtype=torch.uint8), which)
        assert frozen == tr.halves[1-which].signature()
        assert tr.count == j+1
        active = torch.from_numpy(a if which == 0 else ~a)
        grad = parameters_to_vector([p.grad for p in tr.model.parameters()]).double()
        clocks[which] += 1
        t = clocks[which]
        assert [h.clock for h in tr.halves] == clocks
        v[active] = .9*v[active] + .1*grad[active]
        w[active] = .999*w[active] + .001*grad[active].square()
        x[active] -= .0003*(v[active]/(1-.9**t))/((w[active]/(1-.999**t)).sqrt()+1e-8)
        torch.testing.assert_close(tr.live, x.float(), rtol=1e-6, atol=2e-7)
