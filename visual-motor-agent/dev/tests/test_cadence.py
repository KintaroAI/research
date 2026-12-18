"""Unit checks independent of the GPU archive for the repeated-return trainer."""
import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import cadence as C
import cadence_tape as T
import worlds_train as W


def small():
    return C.L.Model(dict(W.MODEL, code=4, depth=2, d_model=16, layers=2, heads=2))


@pytest.mark.parametrize("block", (1, 2000, 20000))
@pytest.mark.parametrize("seed", (1, 2))
def test_plan(block, seed):
    rows = np.asarray(list(C.plan(block, seed)))
    expected = np.tile(np.repeat([seed-1, 2-seed], block), T.LENGTH // block)
    np.testing.assert_array_equal(rows[:, 0], expected)
    for d in range(2):
        np.testing.assert_array_equal(rows[rows[:, 0] == d, 1], np.arange(T.LENGTH))
    for end in C.ENDS:
        assert rows[end-block-1, 0] == seed-1
        assert rows[end-1, 0] == 2-seed
        assert rows[end-block-1, 1] == rows[end-1, 1] == end//2 - 1
    assert (rows[:, 1] >= 31).sum() == 239938


def test_tape_vs_original():
    for domain, env in T.environments().items():
        s = W.Stream(env, 1, 80, "cpu")
        draws = T.draws(1, 80)
        for _ in range(31):
            s.append()
        for starts in draws:
            s.append()
            expected = s.sample(32, 8)
            windows = s.frames.unfold(0, 32, 1).movedim(-1, 1)
            assert torch.equal(windows.index_select(0, torch.from_numpy(starts)), expected)
        assert s.draws.hexdigest() == T.digest(draws)


def test_ema_and_reward(tmp_path):
    m = small()
    copy0 = {key: p.clone() for key, p in m.state_dict().items()}
    avg = C.Averages(m, True)
    initial = avg.live.double()
    avg.live.add_(.25)
    later = avg.live.double()
    avg.advance(True, False)
    for key, a in avg.values.items():
        half = 7000 if key in ("Reward", "Control") else int(key[1:])
        scale = 32 if key == "Reward" else 1
        target = initial + (later - initial) * (1 - 2**(-scale/half))
        torch.testing.assert_close(a, target, rtol=0, atol=1e-15)
        (tmp_path / key).mkdir()
    (tmp_path / "Live").mkdir()
    assert torch.equal(avg.live.double(), later)
    avg.write(tmp_path, 2000)
    for name in ("Live", *avg.values):
        data = torch.load(tmp_path / name / "ckpt_00002000.pt", weights_only=True)
        assert data["cfg"] == m.cfg
        assert data["state"].keys() == copy0.keys()
        saved = torch.cat([data["state"][k].flatten() for k in copy0])
        target = avg.live if name == "Live" else avg.values[name].float()
        assert torch.equal(saved, target)
    assert torch.equal(avg.values["Control"], avg.values["H7000"])
    avg.advance(False, True)
    torch.testing.assert_close(avg.values["Control"], avg.values["Reward"])


def test_delay_excludes_warmup():
    success = np.zeros(800, dtype=bool)
    success[[5, 31, 32, 799]] = True
    flags = [C.flags(success, n) for n in range(31, len(success))]
    assert [i for i, f in enumerate(flags) if f[0]] == [0, 1, 768]
    assert [i for i, f in enumerate(flags) if f[1]] == [512, 513]


def test_joint_gradients_and_copies_match_original():
    torch.manual_seed(8)
    reference = small()
    live = copy.deepcopy(reference)
    opts = [torch.optim.AdamW(ps, lr=.0003, weight_decay=0.)
            for ps in (reference.painters(), reference.predictor.parameters())]
    tr = C.Trainer(live, "Short", graph=False)
    for _ in range(3):
        batch = torch.randint(256, tr.batch.shape, dtype=torch.uint8)
        losses = C.L.update(reference, *opts, batch)
        current = tr.step(batch, True, False)
        assert tuple(current.tolist()) == losses
        for a, b in zip(reference.parameters(), live.parameters(), strict=True):
            assert torch.equal(a.grad, b.grad) and torch.equal(a, b)


def test_gains_are_bounded_and_local():
    m = small()
    home = C.Balance(m)
    home.power.fill_(1.)
    home.power[0, :2] = torch.tensor([1.e-8, 1.e8])
    before = copy.deepcopy(m.state_dict())
    home.adjust()
    a = before["predictor.blocks.0.mlp.0.weight"]
    b = home.layers[0].weight.detach()
    assert 1 < b[0].norm()/a[0].norm() < 1.00101
    assert .99899 < b[1].norm()/a[1].norm() < 1
    for k, p in m.state_dict().items():
        if not k.startswith("predictor.blocks.0.mlp.0."):
            assert torch.equal(before[k], p)
