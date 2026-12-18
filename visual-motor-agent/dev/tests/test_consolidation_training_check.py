"""Tests for the independent replay and component checks in vm-00190."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
import consolidation_training_check as A
import rehearsal as R
import worlds_train as T


@pytest.mark.parametrize("domain,seed", [("discs", 1), ("court", 2)])
def test_regenerate_inputs(domain, seed):
    env = R.worlds()[domain]
    stream = T.Stream(env, seed, 96, "cpu")
    for _ in range(96):
        stream.append()
        if stream.ticks >= 32:
            stream.sample(32, 8)
            stream.updates += 1
    before = (stream.record(), stream.rng.bit_generator.state)
    assert A.inputs(env, seed, 96) == before
    assert A.inputs(env, seed, 95)[0]["frames"] != before[0]["frames"]


def test_components_both_views_and_norms():
    s, f = torch.tensor([1., 2.], dtype=torch.float64), torch.tensor([.1, .2], dtype=torch.float64)
    initial = {"w": torch.tensor([1., 1.])}
    components = dict(slow={"w": s}, fast={"w": f})
    combined, slow = {"w": (s+f).float()}, {"w": s.float()}
    row = dict(slow_change=1., fast_norm=np.sqrt(.05))
    A.check_split(components, initial, combined, slow, row, False)
    with pytest.raises(ValueError):
        A.check_split(components, initial, combined, slow, row, True)
    with pytest.raises(AssertionError):
        A.check_split(components, initial, combined, slow, dict(row, fast_norm=.2), False)
    with pytest.raises(AssertionError):
        A.check_split(components, initial, combined, initial, row, False)
    components["fast"]["w"] = -f
    with pytest.raises(AssertionError):
        A.check_split(components, initial, combined, slow, row, False)


def test_optimizer_must_have_inherited_steps():
    model = A.L.Model(dict(A.MODEL, code=4, depth=2, d_model=16, layers=1, heads=2))
    opts = R.optimizers(model)
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    for opt in opts:
        opt.step()
    bundle = dict(optimizers=[o.state_dict() for o in opts])
    A.optimizers(bundle, model, 1)
    with pytest.raises(ValueError, match="step"):
        A.optimizers(bundle, model, 2)
    bundle["optimizers"][1]["state"][0]["exp_avg"].fill_(float("nan"))
    with pytest.raises(ValueError, match="exp_avg"):
        A.optimizers(bundle, model, 1)
