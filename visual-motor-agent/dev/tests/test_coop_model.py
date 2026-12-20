"""Task 00224. Local motion, shared decisions, causal history and replay isolation."""
import pytest
import torch

import coop_model as C
import composite_eval as E


def moving():
    x = torch.full((2, 24, 64, 64), 20, dtype=torch.uint8)
    for i in range(24):
        x[0, i, 5:12, 11+i%4:18+i%4] = 104
        x[1, i, 11+i%4:18+i%4, 5:12] = 104
    return x


def test_motion_direction_and_connectivity():
    x = moving()
    direction, mass = C.motion(x)
    for batch, tile in ((0, 1), (1, 4)):
        assert (mass[batch, :, [0, tile]] > 0).all()
        assert (direction[batch, :, [0, tile], batch] > .99).all()
        assert (direction[batch, :, [0, tile], 1-batch].abs() < .01).all()
    group = C.components(x)
    assert group[0, :, 0, 1].all() and group[1, :, 0, 4].all()
    static = x[:, :1].expand_as(x)
    assert torch.equal(C.components(static), torch.eye(16, dtype=torch.bool).expand_as(group))


def test_graph_thresholds_transitivity_and_no_wrap():
    eye = torch.eye(16, dtype=torch.bool)
    adj = C.neighbors()
    assert adj.sum() == 48 and not adj[3, 4] and not adj[0, 5]
    direction = torch.tensor([1., 0.]).expand(16, 2).clone()
    center = torch.zeros(16, 2)
    live = torch.zeros(16, dtype=torch.bool)
    live[:4] = True
    center[:4, 0] = torch.tensor([0., 10., 20., 31.])
    def check():
        return C.groups(center, live, direction, adj, eye)
    assert check()[0].nonzero().flatten().tolist() == [0, 1, 2]
    direction[1, 0] = -1.
    assert torch.equal(check(), eye)
    direction[1, 0] = .5
    direction[1, 1] = 3**.5/2
    assert check()[0, 2]
    live[1] = False
    assert torch.equal(check(), eye)
    center.zero_()
    live.fill_(True)
    direction[1] = direction[0]
    assert check().all()


def test_strongest_linked_member_only_and_tie():
    group = torch.eye(16, dtype=torch.bool).expand(1, 6, 16, 16).clone()
    group[:, :, :3, :3] = True
    parent = torch.arange(15, -1, -1).expand(1, 5, 16)
    valid = torch.zeros_like(parent, dtype=torch.bool)
    valid[:, :3, 1:3] = True
    mass = torch.ones(1, 6, 16)
    mass[:, :, 0] = 100.
    mass[0, 1, 2] = 5.
    source, ok = C.shared_links(group, mass, parent, valid)
    assert ok.sum() == 9
    assert (source[0, 0, :3] == 13).all()
    assert (source[0, 1:3, :3] == 14).all()


@pytest.mark.parametrize("seed", [1, 2])
def test_singletons_match_persist(seed):
    model = C.build("Coop", seed)
    baseline = C.M.build("Persist", seed)
    torch.testing.assert_close(model.state_dict(), baseline.state_dict(), atol=0, rtol=0)
    x = torch.zeros_like(moving())
    x[:, ::2, 5:12, 5:12] = 174
    x[:, 1::2, 6:13, 5:12] = 174
    a = model.predictor.blocks[2].mlp.prepare(x)
    b = baseline.predictor.blocks[2].mlp.prepare(x)
    torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_votes_holds_and_blank_slots():
    layer = C.build("Coop", 1).predictor.blocks[2].mlp
    x = moving()[:1]
    ids, age = layer.prepare(x)
    assert torch.equal(ids[0, :, 0], ids[0, :, 1])
    assert age[0, :, 1, 0].tolist() == [0, 1, 2, 0, 1, 2]
    f, _, _ = C.M.cues(x, layer.xy_bins)
    z = (f[0, 0, :2] @ layer.projection).view(2, 32, 10)
    winners = z.argmax(-1) + 10*torch.arange(32)
    scores = layer.votes[winners].sum((0, 1))
    assert torch.equal(ids[0, 0, 0], scores.topk(2).indices)
    slots = layer.fixed.reshape(1, 8, 16, 2)
    assert torch.equal(slots[:, 6:], ids[:, -1:].expand(-1, 2, -1, -1))


def test_causal_replay_and_forecast_carry():
    model = C.build("Coop", 1)
    layer = model.predictor.blocks[2].mlp
    x = torch.from_numpy(E.observed(E.W.exam(1001, 3))[:2])
    first = layer.prepare(x)
    changed = x.clone()
    changed[:, 12:] = 0
    other = layer.prepare(changed)
    assert torch.equal(first[0][:, :3], other[0][:, :3])
    assert torch.equal(first[0], layer.prepare(x)[0])
    prepare = layer.prepare
    inputs, states = [], []
    def record(observed, carry=None):
        assert carry is (states[-1] if states else None)
        inputs.append(observed)
        states.append(prepare(observed, carry))
        return states[-1]
    layer.prepare = record
    predictions, choices = E.rollout(model, x)
    assert len(states) == 4 and torch.equal(choices[:, :6], first[0])
    for i in range(1, 4):
        assert torch.equal(inputs[i], torch.cat((x, predictions[:, :8*i]), 1)[:, -24:])
        for prev, now in zip(states[i-1], states[i]):
            assert torch.equal(prev[:, 2:], now[:, :4])
