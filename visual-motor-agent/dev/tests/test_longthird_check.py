"""Task 00417. Prefix integrity, sample selection and a late private optimizer replay on CPU."""
import hashlib
from unittest.mock import patch

import numpy as np
import pytest
import torch

import longthird as train
import longthird_check as check
import tencontest_grad as grad
from tencontest_inputs import simulate


def test_schedule_and_sampling_across_the_continuation():
    assert train.SAVES == check.SAVES
    assert train.FULL == check.FULL
    assert train.ORDER == check.ORDER
    assert train.NAMES == ("P1", "P2", "New") and train.SEED == 41501
    origins = np.arange(40, 1000000-7, 16)
    indices = check.sample_indices(origins)
    np.testing.assert_array_equal(train.sample(origins), indices, strict=True)
    saved = origins[indices]
    assert len(indices) == 3681 and (saved < 60000).sum() == 718
    for a, b in ((474000, 480000), (978000, 1000000)):
        np.testing.assert_array_equal(saved[(saved >= a) & (saved < b)], np.arange(a+8, b, 16))


def test_archived_arrays_and_manifest_are_byte_exact(tmp_path):
    path = tmp_path/"early.npz"
    np.savez(path, costs=np.array([0., .25], np.float32), images=np.array([8, 7], np.uint8))
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
    current = dict(costs=np.array([0., .25, 0.], np.float32), images=np.array([8, 7, 4], np.uint8))
    with np.load(check.authenticated(tmp_path, files, path.name)) as early:
        check.array_prefix(current, early, "trial")
        current["costs"][0] = -0.
        with pytest.raises(ValueError, match="trial/costs"):
            check.array_prefix(current, early, "trial")
        current["costs"][0] = 0.
        current["images"][1] += 1
        with pytest.raises(ValueError, match="trial/images"):
            check.array_prefix(current, early, "trial")
        with pytest.raises(ValueError, match="fields"):
            check.array_prefix(dict(current, other=np.zeros(1)), early, "trial")
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="early.npz"):
        check.authenticated(tmp_path, files, path.name)


@pytest.mark.parametrize("domain", ["discs", "court"])
def test_motion_start_after_redraw(domain):
    env = check.source.cadence_tape.environments()[domain]
    visits = np.zeros((3, 1, 64, 64), np.uint8)
    simulate(visits, env, 417)
    simulate(visits[1:2], env, 418)
    original = dict(env=env, open_seeds=[1001], open_histories=1024, history_ticks=24,
                    retained_matches=0)
    batches = [dict(seed=417, visits=[0, 1, 2], rejected_matches=[[1, 0, 6], [1, 1, 7]]),
               dict(seed=418, visits=[1], rejected_matches=[])]
    check.motion(visits, dict(original, batches=batches), original)
    with pytest.raises(ValueError, match="Missing motion"):
        check.motion(visits, dict(original, batches=batches[:1]), original)
    visits[1, 0, 0, 0] ^= 1
    with pytest.raises(ValueError, match="Wrong motion visit"):
        check.motion(visits, dict(original, batches=batches), original)


def test_late_predictions_and_incumbent_average_are_both_checked():
    origins = np.array([40, 60008, 474008, 978008])
    log = dict(origin=origins, errors=np.tile((np.array([3, 3, 0])/255)**2, (4, 1)),
               mean=np.zeros(4))
    frames = np.broadcast_to(np.uint8(125), (978016, 64, 64))
    samples = dict(indices=np.array([0, 2, 3]), pixels=np.full((3, 3, 8, 64, 64), 125, np.uint8))
    samples["pixels"][:, 0] += 3
    samples["pixels"][:, 1] -= 3
    assert list(check.sample_costs(samples, log, frames)) == [0, 2, 3]
    log["mean"][-1] = .001
    with pytest.raises(ValueError, match="978008"):
        check.sample_costs(samples, log, frames)
    log["mean"][-1] = 0
    samples["pixels"][1, 2] += 2
    with pytest.raises(ValueError, match="474008"):
        check.sample_costs(samples, log, frames)


class Codec:
    @staticmethod
    def codes(x):
        return x[:, :, 0, 0].reshape(1, -1, 4, 1, 1).float()/255

    @staticmethod
    def paint(z):
        return z.flatten(1, 2).expand(-1, -1, 64, 64).contiguous()


class Predictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(2, 4, 1, 1))

    def ahead_block(self, z):
        return self.bias[None]


def toy():
    net = Predictor()
    bank = train.T.M.Bank(net, 3, 2)
    for i, value in enumerate((.1, .2, .01)):
        bank.rows[i, 0].fill_(value)
        bank.rows[i, 1].fill_(.0001*(i+1))
        bank.rows[i, 2].fill_(.001*(i+1))
        bank.steps[i] = (993200, 994000, 4738)[i]
    return train.T.Pair(Codec(), net, bank, graph=False)


def test_late_replay_across_private_adamw_comparison_and_final_snapshot(tmp_path):
    start, stop = 996000, 996224
    tape = torch.zeros((stop-start+31, 64, 64), dtype=torch.uint8)
    tape[:31] = 1
    for subdir in ("weights", "moments"):
        (tmp_path/subdir).mkdir()
    pair, active = toy(), [0, 1]
    train.T.snapshot(tmp_path, start, pair, active, (start, stop))
    for t in range(start+1, stop+1):
        end = t-start+31
        if t % 16 == 8:
            ids = active+[3-sum(active)]
            pending = pair.issue(tape[None, end-24:end], ids)
        pair.activate(active)
        pair.step(tape[None, end-32:end])
        if t % 16 == 0:
            costs = train.T.errors(pending, tape[None, end-8:end])
            active = check.audit.verdict(ids, costs)
    assert 2 in active
    train.T.snapshot(tmp_path, stop, pair, active, (start, stop))
    probe = toy()
    probe.bank.rows.zero_()
    with patch.object(grad, "MODELS", 3):
        original = grad.snapshot(tmp_path, start, probe.bank, restore=True)
        after = check.replay(probe, original, tape, start, stop, None)
        assert after == grad.snapshot(tmp_path, stop, probe.bank)
        assert torch.equal(pair.bank.steps, probe.bank.steps)
        probe.bank.rows[2, 1, 0] += 1
        with pytest.raises(ValueError, match="moments"):
            grad.snapshot(tmp_path, stop, probe.bank)
