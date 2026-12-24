"""CPU checks for the cursor continuation and learning-rule audits."""
from unittest.mock import patch

import numpy as np
import pytest
import torch

import command_schedule as plan
import command_train as train
import command_verify as check
import cursor_world


def test_plan_and_inventory():
    assert check.PARENT == plan.PARENT
    assert check.REPLAY == plan.STEPS
    assert check.AUDIT == plan.AUDIT
    assert check.START == plan.RESUME
    assert check.SPARSE == train.BUDGET
    assert check.rate("Slow") == train.RATES["Dense"]
    for n, arms in check.ARMS.items():
        for name in arms:
            assert check.SAVES[n] == plan.SCHEDULE[n][name]
            assert check.AUDIT[n][0] == check.START[n]
    assert len(check.SAVES[410]) == 27


def test_motion_windows_by_frame_and_update():
    # Label the first incoming Discs frame 1 and the final cursor frame 0.
    tape = np.arange(-30, 600)
    for step in (1, 2, 4, 8, 16, 32, 500):
        for name in ("Fresh", "Mixed"):
            actual = check.window(100000+step, name, None, None, None, tape)
            start = train.motion_start(100000+step, name)
            np.testing.assert_array_equal(actual, tape[start:start+32])
            assert actual[-1] == step+(31 if name == "Fresh" else 0)
            assert (actual <= 0).sum() == (0 if name == "Fresh" else max(0, 32-step))
    np.testing.assert_array_equal(check.window(100032, "Mixed", None, None, None, tape),
                                  check.window(100001, "Fresh", None, None, None, tape))


def test_recovery_carries_history_and_checks_original_prefix(tmp_path):
    practice = cursor_world.demonstrations(100000, 42202)
    back = cursor_world.demonstrations(12000, 42203)
    parent = tmp_path/"old.npz"
    np.savez(parent, **{"teach": practice, "return": back[:500]})
    np.savez(tmp_path/"demos.npz", **{"teach": practice, "return": back})
    first, last = train.C.windows(practice), train.C.windows(back)
    info = dict(first=check.digest(first), last=check.digest(last))
    a, b = check.check_demos(tmp_path, parent, 409, info)
    assert not back[500, 3]
    np.testing.assert_array_equal(b[500, :6], b[499, 2:])
    ids = np.arange(1296*6)
    for tick in (300501, 300506, 312000):
        row = check.window(tick, "Return", ids, a, b, None)
        np.testing.assert_array_equal(row, last[tick-300001].repeat(4))
    back[499, 2] ^= 1
    np.savez(tmp_path/"demos.npz", **{"teach": practice, "return": back})
    with pytest.raises(ValueError, match="return prefix"):
        check.check_demos(tmp_path, parent, 409, info)


def test_overlap_on_restored_dense_optimizer(tmp_path):
    folder = tmp_path/"Mixed"
    folder.mkdir()
    rows = np.zeros((500, 6), np.float32)
    rows[:, 2:4] = check.R.WIDTH
    np.save(folder/"trace.npy", rows)
    check.trace(folder, 100000, 100500)
    rows[0, 3] = 0
    np.save(folder/"trace.npy", rows)
    with pytest.raises(ValueError, match="dense trace"):
        check.trace(folder, 100000, 100500)


class Codec:
    @staticmethod
    def codes(frames):
        return frames[:, :, 0, 0].reshape(1, -1, 4, 1, 1).float()/255

    @staticmethod
    def paint(z):
        return z.flatten(1, 2).expand(-1, -1, 64, 64).contiguous()


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.zeros(2, 4, 1, 1))
        self.bias = torch.nn.Parameter(torch.zeros_like(self.scale))

    def ahead_block(self, z):
        return self.scale*z[:, -2:]+self.bias


def fixture(folder, clips, start):
    name = folder.name
    for sub in ("optimizer", "weights"):
        (folder/sub).mkdir(parents=True)
    budget = train.BUDGET.get(name, 16)
    learner = train.Trainer(Codec(), Net(), torch.linspace(-.1, .1, 16),
                            "Random" if budget < 16 else "Dense", lr=check.rate(name), k=budget)
    if start:
        learner.opt.steps.fill_(start)
        learner.opt.mask.fill_(True)
        learner.opt.m.fill_(.005)
        learner.opt.v.fill_(.0002)
    rows = []
    with torch.random.fork_rng(devices=[]), patch.object(torch.cuda, "get_rng_state", torch.get_rng_state):
        torch.set_rng_state(torch.Generator().manual_seed(41801).get_state())
        train.snapshot(folder, 410, name, start, learner.opt)
        for tick, x in enumerate(clips, start+1):
            learner.batch.copy_(torch.from_numpy(x)[None])
            rows.append(learner.update().numpy())
            if tick in check.AUDIT[410]:
                train.snapshot(folder, 410, name, tick, learner.opt)
    np.save(folder/"trace.npy", np.stack(rows))
    return check.trace(folder, start, start+len(clips))


@pytest.fixture
def toy(monkeypatch):
    for module in (check.prior, check.R, check.V):
        monkeypatch.setattr(module, "WIDTH", 16)
    monkeypatch.setattr(check.R, "K", 2)
    monkeypatch.setattr(check.W, "K", 6)
    for module, attr in ((train, "BUDGET"), (check, "SPARSE")):
        monkeypatch.setattr(module, attr, dict(Random=2, Thirty=6))
    return np.random.default_rng(423).integers(256, size=(10, 32, 64, 64), dtype=np.uint8)


@pytest.mark.parametrize("arm,start", [("Slow", 0), ("Mixed", 100000)])
def test_dense_clocks_rates_and_losses(tmp_path, toy, arm, start, monkeypatch):
    ticks = (start, start+1, start+9, start+10)
    monkeypatch.setitem(check.AUDIT, 410, ticks)
    monkeypatch.setitem(train.AUDIT, 410, ticks)
    monkeypatch.setitem(train.SCHEDULE[410], arm, ticks)
    folder = tmp_path/arm
    data = fixture(folder, toy, start)
    for i in (0, 9):
        before, after = (check.optimizer(folder, t) for t in (start+i, start+i+1))
        check.replay(before, after, arm, toy[i], data[i], Codec(), Net())
        with pytest.raises(ValueError, match="losses"):
            check.replay(before, after, arm, toy[3], data[i], Codec(), Net())
        other = "Slow" if arm == "Mixed" else "Mixed"
        with pytest.raises(ValueError, match="Adam weights"):
            check.replay(before, after, other, toy[i], data[i], Codec(), Net())


def test_random_clocks_masks_and_rng(tmp_path, monkeypatch, toy):
    ticks = (0, 1, 5, 6, 9, 10)
    monkeypatch.setitem(check.AUDIT, 410, ticks)
    monkeypatch.setitem(train.AUDIT, 410, ticks)
    for arm in ("Random", "Thirty"):
        folder = tmp_path/arm
        rows = fixture(folder, toy, 0)
        assert check.masks(folder, rows, torch.device("cpu")) == [0, 0, 0]
        for t in (1, 6, 10):
            old, new = check.optimizer(folder, t-1), check.optimizer(folder, t)
            check.replay(old, new, arm, toy[t-1], rows[t-1], Codec(), Net())
    target = tmp_path/"Random/optimizer/9.npz"
    with np.load(target) as f:
        fields = dict(f)
    fields["rng"][0] ^= 1
    np.savez(target, **fields)
    with pytest.raises(ValueError, match="RNG state"):
        check.masks(folder, rows, torch.device("cpu"))
    fields["rng"][0] ^= 1
    fields["steps"][0] += 1
    np.savez(target, **fields)
    with pytest.raises(ValueError, match="clocks"):
        check.masks(folder, rows, torch.device("cpu"))
