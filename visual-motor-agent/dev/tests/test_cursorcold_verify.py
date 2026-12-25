"""Task 00446. Counterexamples for the two-phase audit."""
import json

import numpy as np
import pytest
import torch

import cursorcold_verify as audit
import cursorteach_verify
from salience import LocalAdam


def stream(coefficients):
    return dict(penalty=np.asarray(coefficients, np.float32),
                teacher_loss=np.full((len(coefficients), 2), .02, np.float32))


def test_ramp_begins_at_zero_and_reaches_full_strength_at_20000():
    hits = np.ones(20001, bool)
    data = stream(np.r_[np.linspace(0., .571546, 20000), .571546])
    audit.schedule("Ramp", data, hits)
    for t in (1, 2, 19999, 20000, 20001):
        bad = data["penalty"].copy()
        bad[t-1] += 1.e-6
        with pytest.raises(ValueError, match="penalty"):
            audit.schedule("Ramp", stream(bad), hits)


def test_reward_includes_demonstrated_click_renewal_and_three_later_decisions():
    hits = np.array([0, 1, 0, 1, 0, 0, 0, 0], bool)
    data = stream([1, .1, .1, .1, .1, .1, .1, 1])
    audit.schedule("Reward", data, hits)
    with pytest.raises(ValueError, match="penalty"):
        audit.schedule("Mean", data, hits)
    data["penalty"][6] = 1
    with pytest.raises(ValueError, match="penalty"):
        audit.schedule("Reward", data, hits)


def test_play_has_no_ramp_restart_and_only_discounts_actual_hits():
    data = dict(before=np.array([[0, 1, 5], [1, 1, 5], [1, 1, 5], [1, 2, 6]]),
                after=np.array([[0, 1, 5], [1, 1, 5], [1, 2, 6], [1, 2, 6]]),
                actions=np.frombuffer(b"CUCC", "S1"))
    for arm in ("Ramp", "Mean"):
        audit.schedule(arm, dict(data, **stream([.571546]*4)), None)
    with pytest.raises(ValueError, match="penalty"):
        audit.schedule("Ramp", dict(data, **stream([0]*4)), None)
    reward = dict(data, **stream([1, 1, .1, .1]))
    assert audit.schedule("Reward", reward, None).tolist() == [False, False, True, False]
    with pytest.raises(ValueError, match="control"):
        audit.schedule("Control", reward, None)
    reward["actions"] = np.frombuffer(b"CULC", "S1")
    with pytest.raises(ValueError, match="refresh"):
        audit.schedule("Reward", reward, None)


def test_moving_teacher_and_student_must_each_survive_boundary(tmp_path, monkeypatch):
    for module in (audit, cursorteach_verify):
        monkeypatch.setattr(module, "WIDTH", 2)
    for sub in ("demos", "arms"):
        for key in ("weights", "teacher", "optimizer"):
            (tmp_path/sub/"Reward"/key).mkdir(parents=True)
    start, live = (tmp_path/sub/"Reward" for sub in ("demos", "arms"))
    w = np.array([.5, 1], np.float32)
    for folder, t in ((start, 100000), (live, 0)):
        np.save(folder/f"weights/{t}.npy", w)
        np.save(folder/f"teacher/{t}.npy", w/2)
    path = start/"optimizer/100000.npz"
    np.savez(path, weights=w, m=w/4, v=w/8, steps=np.int64(100000))
    initial, slow, parent = audit.starts(tmp_path, "Reward", False)
    np.testing.assert_array_equal(initial["m"], w/4)
    np.testing.assert_array_equal(initial["v"], w/8)
    np.testing.assert_array_equal(slow, w/2)
    assert parent == audit.digest(path.read_bytes())
    np.save(live/"teacher/0.npy", w)
    with pytest.raises(ValueError, match="teacher transfer"):
        audit.starts(tmp_path, "Reward", False)
    np.save(live/"weights/0.npy", w/2)
    with pytest.raises(ValueError, match="student transfer"):
        audit.starts(tmp_path, "Reward", False)


def test_reject_inherited_predictor_moments_or_clock(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "WIDTH", 2)
    w = np.array([.5, 1], np.float32)
    monkeypatch.setattr(audit, "RANDOM", audit.digest(w))
    empty = dict(weights=w, m=w*0, v=w*0, steps=np.int64(0))
    path = tmp_path/"start.npz"
    np.savez(path, **empty)
    audit.state(path, 0)
    for key, value in (("weights", -w), ("steps", np.int32(0)), ("steps", np.int64(100000)),
                       ("m", w), ("v", w), ("v", -w)):
        np.savez(path, **dict(empty, **{key: value}))
        with pytest.raises(ValueError):
            audit.state(path, 0)


def test_demo_metadata_binds_all_three_hashes_and_schedule(tmp_path):
    path = tmp_path/"Ramp"
    path.mkdir()
    hashes = dict(clips="a", lights="b", ids="c")
    info = dict(number=431, arm="Ramp", device="NVIDIA RTX 3090", parent="source", updates=100000,
                vision=audit.V.shared_vision.SHA256, ticks=list(audit.TICKS), seed=23301, light_seed=42601,
                clock=100000, lr=3e-5, teacher_rate=.0001, penalty=.571546, hit_penalty=.571546,
                length=0, ramp=20000, **hashes)
    (path/"info.json").write_text(json.dumps(info))
    audit.settings(path, True, "source", hashes)
    for field in (*hashes, "parent", "teacher_rate", "ramp", "seed", "clock"):
        (path/"info.json").write_text(json.dumps(dict(info, **{field: 0})))
        with pytest.raises(ValueError, match="settings"):
            audit.settings(path, True, "source", hashes)


@pytest.mark.parametrize("base,rate", [(0, 3.e-5), (100000, 3.e-6)])
def test_audit_dense_adam_with_clock_and_nonzero_inherited_moments(base, rate):
    rng = torch.Generator().manual_seed(1)
    opt = LocalAdam(torch.randn(9, generator=rng), lr=rate)
    if base:
        opt.m.copy_(torch.randn(9, generator=rng))
        opt.v.copy_(torch.rand(9, generator=rng))
        opt.steps.fill_(base)
    values = tuple(t.clone() for t in (opt.weights, opt.m, opt.v))
    for i in range(1, 21):
        gradient = torch.randn(9, generator=rng)
        opt.advance(gradient, torch.ones_like(opt.mask))
        values = audit.advance(*values, gradient, base+i, rate)
        for x, expected in zip(values, (opt.weights, opt.m, opt.v), strict=True):
            torch.testing.assert_close(x, expected, rtol=0, atol=0)


def test_demonstration_includes_full_commands_and_final_board_loss():
    class Codec:
        codes = paint = staticmethod(lambda x: x.float())

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.delta = torch.nn.Parameter(torch.zeros(1))

        def ahead_block(self, past):
            assert torch.is_grad_enabled() and past.size(1) == 24
            return torch.cat([torch.ones_like(past[:, :4])*self.delta,
                              torch.ones_like(past[:, :4])*2*self.delta], dim=1)

    frames = torch.zeros(1, 32, 2, 2)
    args = Codec(), Net(), torch.tensor([.5]), frames
    audit.check_demo(*args, np.array([.625, .625, 1.], np.float32))
    with pytest.raises(ValueError, match="losses"):
        audit.check_demo(*args, np.array([.625, .625, .625], np.float32))
