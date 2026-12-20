"""Task 00225. Workload, blank queries and matched replay controls."""
import numpy as np
import pytest
import torch

import shuffle_eval as S


def test_cycle_every_subset_size_and_inactive_tiles():
    active = np.arange(16) < np.arange(17)[:, None, None]
    active = np.broadcast_to(active, (17, 12, 16))
    priority = S.priorities(1001, 3, 17)
    index = S.sources(active, priority)
    for d, b, g in np.ndindex(4, 17, 12):
        order = sorted(range(b), key=lambda i: priority[d, b, g, i])
        expected = np.arange(16)
        expected[order] = order[1:]+order[:1]
        np.testing.assert_array_equal(index[d, b, g], expected)
    np.testing.assert_array_equal(priority, S.priorities(1001, 3, 17))
    assert not np.array_equal(priority, S.priorities(1001, 4, 17))


def test_grid_reuse_and_blank_queries():
    ids = torch.arange(12).view(1, 12, 1, 1).expand(3, -1, 16, 2)
    for start in range(0, 8, 2):
        x = S.window(ids, start)
        assert x[0, :, 0, 0].tolist() == list(range(start, start+6)) + [start+5]*2
        if start:
            assert torch.equal(x[:, :4], S.window(ids, start-2)[:, 2:6])


def test_activity_rules_static_and_motion():
    x = torch.full((1, 24, 64, 64), 20, dtype=torch.uint8)
    x[:, :, 0:4, 0:4] = 100
    x[:, 1, 0:4, 16:20] += 2
    x[:, 2, 0:4, 32:36] += 3
    assert S.activity(x, "Fixed").sum() == 8
    for arm in ("Persist", "Coop"):
        assert S.activity(x, arm).nonzero().tolist() == [[0, 0, 2]]
    with pytest.raises(ValueError):
        S.activity(x, "Dense")


@pytest.mark.parametrize("factory,arm", [(S.E.T.build, "Fixed"), (S.M.build, "Persist"), (S.C.C.build, "Coop")])
def test_normal_identity_ablated_and_counterfactual(factory, arm):
    m = factory(arm, 1).eval()
    x = torch.from_numpy(S.E.observed(S.E.W.exam(1001, 3))[:2])
    natural, original = S.E.rollout(m, x)
    removed, _ = S.E.rollout(m, x, True)
    normal, ids = S.predict(m, x)
    assert torch.equal(natural, normal)
    assert torch.equal(original, S.window(ids, 0))
    data, route, movies = S.intervene(m, arm, x, S.priorities(1001, 3, len(x)), movie=True)
    np.testing.assert_array_equal(movies["removed"], removed.numpy())
    np.testing.assert_array_equal(movies["normal"], normal.numpy())
    np.testing.assert_array_equal(route["ids"], ids.numpy())
    expected = np.take_along_axis(route["ids"], route["source"][0, ..., None], axis=2)
    choices = []
    layer = m.predictor.blocks[2].mlp
    hook = layer.register_forward_hook(lambda mod, args, output: choices.append(mod.choices.clone()))
    changed, _ = S.predict(m, x, torch.from_numpy(expected).long())
    hook.remove()
    np.testing.assert_array_equal(changed.numpy(), movies["shuffled"])
    np.testing.assert_array_equal(data[0], movies["shuffled"][:, [7, 15, 31]])
    for block, assigned in enumerate(choices):
        want = expected[:, list(range(2*block, 2*block+6))+[2*block+5]*2]
        np.testing.assert_array_equal(assigned.numpy().reshape(want.shape), want)
        assert torch.equal(torch.bincount(assigned.flatten(), minlength=20),
                           torch.bincount(S.window(ids, 2*block).flatten(), minlength=20))
    # An untrained decoder can quantize distinct latent codes to identical bytes.
    # Verify that the intervention changed the actual MLP response, then reset.
    assert len(choices) == 4 and not torch.equal(choices[0], original.flatten(1, 2))
    outputs = []
    hook = layer.register_forward_hook(lambda mod, args, output: outputs.append(output.clone()))
    S.predict(m, x, torch.from_numpy(expected).long())
    restored, _ = S.E.rollout(m, x)
    hook.remove()
    assert not torch.equal(outputs[0], outputs[4])
    assert torch.equal(restored, normal)


def test_pack_order():
    values = [dict(ids=np.asarray(i), active=np.asarray(i+1), source=np.arange(4)+10*i) for i in range(12)]
    data = S.combine(values)
    assert data["source"].shape == (4, 4, 3)
    assert data["source"][2, 1, 2] == 52
    assert data["ids"][1, 2] == 5
