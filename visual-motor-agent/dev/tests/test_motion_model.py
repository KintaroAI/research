"""Task 00223. Temporal features, causal linking, identity of parameters and rollout state."""
import pytest
import torch

import composite_eval as E
import motion_model as M


def test_weights_identical_to_previous():
    for seed in (1, 2):
        before = M.T.build("Fixed", seed)
        for arm in M.ARMS:
            now = M.build(arm, seed)
            torch.testing.assert_close(now.state_dict(), before.state_dict(), atol=0, rtol=0)
            assert [k for k, _ in now.named_parameters()] == [k for k, _ in before.named_parameters()]


def test_temporal_features_ignore_static_edges_and_match_change_geometry():
    clip = torch.full((2, 24, 64, 64), 32, dtype=torch.uint8)
    clip[:, :, :10, 22:39] = 200
    clip[:, 1:4, 52:56, 12:16] = 112
    clip[:, 5:8, 52:56, 16:20] = 112
    clip[1, :, 52:56] = clip[1, :, 52:56]*2
    features, center, active = M.cues(clip, M.coordinates())
    assert active[0].nonzero().tolist() == [[0, 12], [1, 13]]
    assert torch.allclose(features[0], features[1])
    assert torch.all(features[~active] == 0)
    torch.testing.assert_close(center[0, 0, 12], torch.tensor([13.5, 53.5]))
    parent, valid = M.links(center, active)
    assert valid[0].nonzero().tolist() == [[0, 13]] and parent[0, 0, 13] == 12
    with pytest.raises(ValueError):
        M.cues(clip[:, :23], M.coordinates())


def test_links_are_bounded_and_inactive_tiles_do_not_compete():
    x = torch.zeros(1, 2, 16, 2)
    x[:, 0, 2] = torch.tensor([6., 8.])
    x[:, 0, 5] = torch.tensor([8., 6.])
    active = torch.zeros(1, 2, 16, dtype=torch.bool)
    active[:, 0, [2, 5]] = True
    active[:, 1, 1] = True
    parent, valid = M.links(x, active)
    assert valid.sum() == 1 and parent[0, 0, 1] == 2
    x[:, 1, 1, 0] = -.1
    assert not M.links(x, active)[1].any()


def test_history_gather_and_forced_break():
    # A link can move evidence and choices to an adjacent tile. A gap releases both.
    parent = torch.arange(16).reshape(1, 1, 16).expand(1, 5, 16).clone()
    parent[0, 0, 1] = 0
    linked = torch.ones_like(parent, dtype=torch.bool)
    features = torch.zeros(1, 6, 16, 2)
    features[0, 0, 0] = 1
    trail = M.evidence(features, parent, linked)
    torch.testing.assert_close(trail[0, 5, 1], torch.full((2,), .8**5))
    linked[0, 1, 1] = False
    assert not M.evidence(features, parent, linked)[0, 2:, 1].any()
    fresh = torch.arange(6).view(1, 6, 1, 1).expand(1, 6, 16, 2).clone()
    fresh[0, 0, 0] = 17
    locked, age = M.allocate(fresh, parent, linked, True)
    assert locked[0, :, 1, 0].tolist() == [0, 17, 2, 2, 2, 5]
    assert age[0, :, 1, 0].tolist() == [0, 1, 0, 1, 2, 0]
    assert torch.equal(M.allocate(fresh, parent, linked, False)[0], fresh)
    # The carried last pair was only just selected, so both new grids keep it.
    new = fresh + 5
    ids, _ = M.allocate(new, parent, torch.ones_like(linked), True, (locked, age))
    assert ids[0, :, 1, 0].tolist() == [2, 2, 2, 5, 5, 5]
    assert ids[0, :, 2, 0].tolist() == [0, 3, 3, 3, 9, 9]


@pytest.mark.parametrize("arm", M.ARMS)
def test_no_future_and_no_leak_between_replays(arm):
    torch.manual_seed(47)
    layer = M.build(arm, 1).predictor.blocks[2].mlp
    frames = torch.randint(256, (1, 24, 64, 64), dtype=torch.uint8)
    first, _ = layer.prepare(frames)
    other = frames.clone()
    other[:, 12:] = 20
    later, _ = layer.prepare(other)
    assert torch.equal(first[:, :3], later[:, :3])
    restored, _ = layer.prepare(frames)
    assert torch.equal(first, restored)
    all_grids = layer.fixed.view(1, 8, 16, 2)
    assert torch.equal(all_grids[:, 5], all_grids[:, 7])
    assert torch.equal(all_grids[:, 5], all_grids[:, 6])


@pytest.mark.parametrize("arm", M.ARMS)
def test_predictions_are_the_only_new_observations(arm):
    model = M.build(arm, 1)
    layer = model.predictor.blocks[2].mlp
    observed = torch.from_numpy(E.observed(E.W.exam(1001, 3))[:2])
    inputs, carried = [], []
    original = layer.prepare

    def record(x, carry=None):
        inputs.append(x)
        carried.append(carry)
        return original(x, carry)

    layer.prepare = record
    images, pair = E.rollout(model, observed)
    assert len(inputs) == 4 and carried[0] is None and all(c is not None for c in carried[1:])
    assert pair.shape == (2, 8, 16, 2)
    for j, x in enumerate(inputs):
        assert torch.equal(x, torch.cat((observed, images[:, :j*8]), 1)[:, -24:])
    assert E.rollout(model, observed, ablate=True)[1] is None
    assert torch.equal(images, E.rollout(model, observed)[0])
    assert carried[4] is None
