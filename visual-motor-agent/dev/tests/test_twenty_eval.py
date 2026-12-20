"""Independent checks of full-scene routing, feedback and intervention in vm-00214."""
import numpy as np
import pytest
import torch

import twenty_eval as A


class TinyCodec:
    def codes(self, pixels):
        return pixels[:, 3::4, 0, 0].float()[:, :, None, None, None] / 255

    def paint(self, codes):
        return codes[:, :, 0].repeat_interleave(4, dim=1).expand(-1, -1, 64, 64)


class Delta:
    def __init__(self, number):
        self.number = number
        self.calls = []

    def ahead_block(self, z):
        self.calls.append(z.clone())
        return torch.full_like(z[:, :2], self.number/255.)


def gate(history):
    value = (history[:, -1, 0, 0, 0] * 255).round().long() % 20
    scores = history.new_full((len(value), 20), -10.)
    scores[torch.arange(len(value)), value] = 1.
    scores[torch.arange(len(value)), (value+1) % 20] = 0.
    return scores


def test_each_winner_receives_only_its_own_rows():
    history = torch.zeros(6, 6, 64, 4, 4)
    values = torch.tensor([19, 2, 3, 2, 0, 22])
    history[:, -1] = values[:, None, None, None]/255.
    models = [Delta(i) for i in range(20)]
    nxt, ids, gains = A.routed_block(models, gate, history)
    expected = torch.stack((values, values+1), -1) % 20
    assert torch.equal(ids, expected)
    weight = torch.tensor([1., 0.]).softmax(0)
    torch.testing.assert_close(gains, weight.expand_as(gains))
    delta = (expected*weight).sum(1)/255.
    torch.testing.assert_close(nxt, ((values/255.+delta)[:, None, None, None, None]).expand_as(nxt))
    for m in models:
        active = history[(expected == m.number).any(dim=1)]
        assert len(m.calls) == int(len(active) > 0)
        if len(active):
            assert torch.equal(active, m.calls[0])
    for wrong in (ids[:, :1].expand_as(ids), ids-1, ids+1):
        with pytest.raises(ValueError):
            A.routed_block(models, gate, history, (wrong, gains))


def test_solo_reproduces_ordinary_transformer():
    model = A.E.T.build("Dense", 1).eval()
    with torch.no_grad():
        model.predictor.out.weight.normal_(0., .01)
    observed = torch.randint(256, (3, 24, 64, 64), dtype=torch.uint8)
    pixels, (ids, gains) = A.predict(model, [model.predictor], None, observed)
    assert torch.equal(pixels, A.E.rollout(model, observed)[0])
    assert ids.shape == gains.shape == (3, 4, 1)
    assert (ids == 0).all() and (gains == 1.).all()


def test_reselect_from_own_history_and_hold_destination_weights():
    models = [Delta(i) for i in range(20)]
    obs = torch.ones((2, 24, 64, 64), dtype=torch.uint8)
    obs[1] = 7
    with pytest.raises(ValueError):
        A.predict(TinyCodec(), models, gate, obs[:, :-1])
    normal, (ids, gains) = A.predict(TinyCodec(), models, gate, obs)
    assert torch.equal(normal, A.predict(TinyCodec(), models, gate, obs, (ids, gains))[0])
    # Model i adds i grayscale levels. The normal pair follows the last predicted value.
    expected = torch.tensor([1., 7.])
    for block in range(4):
        assert torch.equal(ids[:, block, 0], expected.round().long() % 20)
        expected += (ids[:, block]*gains[:, block]).sum(1)
        assert torch.equal(normal[:, block*8, 0, 0], expected.round().byte())

    def forbidden(_):
        raise AssertionError("Forced rollout called the gate")

    forced = ids.flip(0), gains
    changed, (actual, weights) = A.predict(TinyCodec(), models, forbidden, obs, forced)
    assert torch.equal(actual, forced[0]) and torch.equal(weights, gains)
    expected = torch.tensor([[1.], [7.]]) + (forced[0]*gains).sum(-1).cumsum(1)
    assert torch.equal(changed[:, 7::8, 0, 0], expected.round().byte())
    assert not torch.equal(changed, normal)


def test_one_cycle_per_assignment_keeps_entire_ranked_schedules():
    source = A.sources()
    assert source.shape == (4, 4, 6, 128) and source.dtype == np.uint8
    np.testing.assert_array_equal(source, A.sources())
    seen = set()
    for row in source.reshape(-1, 128):
        j, cycle = 0, set()
        for _ in range(128):
            cycle.add(j)
            j = row[j]
        assert len(cycle) == 128 and j == 0
        seen.add(tuple(row))
    assert len(seen) == 4*4*6
    ids = torch.arange(6*128*4*2).reshape(6*128, 4, 2)
    perm = source[1, 2]
    changed = A.reassign(ids, perm)
    for p in range(6):
        assert torch.equal(changed[p*128:(p+1)*128], ids[p*128 + torch.tensor(perm[p]).long()])
    perm[0, 0] = perm[0, 1]
    with pytest.raises(ValueError):
        A.reassign(ids, perm)


def test_continuous_trace_uses_every_observation_after_warmup():
    frames = np.zeros((500, 64, 64), dtype=np.uint8)
    frames[:, 0, 0] = np.arange(500) % 250
    models = [Delta(i) for i in range(20)]
    result = A.continuous(TinyCodec(), models, gate, frames, "cpu")
    assert result["ids"].dtype == np.int8 and result["gains"].dtype == np.float32
    assert np.all(result["ids"][:23] == -1) and np.all(result["gains"][:23] == 0.)
    expected = frames[23:, 0, 0].astype(int)
    np.testing.assert_array_equal(result["ids"][23:], np.stack((expected, expected+1), 1) % 20)
    assert sum(len(batch) for m in models for batch in m.calls) == 2*477
    # First code in the history spans t-23 to t-20, even across world switches.
    for m in models:
        starts = np.flatnonzero((result["ids"] == m.number).any(1))-20
        np.testing.assert_allclose(m.calls[0][:, 0, 0, 0, 0], frames[starts, 0, 0]/255.)
