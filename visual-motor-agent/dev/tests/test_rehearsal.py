"""Small CPU replicas of both world orders, including the optimizer switch."""
import hashlib
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import rehearsal as R
import worlds_train as T


SMALL = dict(code=4, depth=2, d_model=16, layers=1, heads=2, batch=3)
OPTIONS = dict(seed=1, length=40, save_every=10, log_every=10, device="cpu", model_cfg=SMALL)


def test_exact_nested_replay_and_preserved_newest():
    updates = R.LENGTH - 31
    previous = np.full((updates, 7), -1)
    for rate, count in zip(R.RATES, [0, 8397, 41989, 83978], strict=True):
        slots = R.plan(rate, updates, 7, *R.generators(1))
        assert (slots >= 0).sum() == count and slots.min() >= -1 and slots.max() < updates
        np.testing.assert_array_equal(slots[previous >= 0], previous[previous >= 0])
        previous = slots

    cfg = R.worlds()["court"]
    test = R.Replay(cfg, 1, 40, "cpu")
    original = T.Stream(cfg, 1, 40, "cpu")
    for stream in (test, original):
        stream.frames[:] = torch.arange(40)[:, None, None]
        stream.ticks = 36
    test.attach(test.frames + 100, np.array([[8, -1, 0]], dtype="<i4"))
    batch = test.sample(32, 4)
    reference = original.sample(32, 4)
    assert torch.equal(batch[[0, 2]], reference[[0, 2]])
    assert batch[0, -1, 0, 0] == 35
    assert torch.equal(batch[1], test.old[8:40]) and torch.equal(batch[3], test.old[:32])
    assert test.replaced == 2 and test.draws.digest() == original.draws.digest()


def test_shared_matches_mixed_inputs_and_masks_only_training(tmp_path, monkeypatch):
    masks = []
    draw = R.regular_wm.draw
    def track(mode, shape, **kwargs):
        assert mode == "mask"
        masks.append(shape)
        return draw(mode, shape, **kwargs)
    monkeypatch.setattr(R.regular_wm, "draw", track)
    model, opts = R.life(tmp_path, arm="Shared", **OPTIONS)
    assert len(masks) == 18 and all(shape == (3, 6, 4, 4, 4) for shape in masks)
    assert all(v["step"] == 18 for o in opts for v in o.state.values())
    shared, mixed = tmp_path / "Shared_s1", tmp_path / "Mixed"
    T.life(mixed, 1, "mixed", steps=80, save_every=10, log_every=10, device="cpu",
           model_cfg=SMALL, config_dir=R.CONFIG)
    assert json.loads((shared / "streams.json").read_text()) == json.loads((mixed / "streams.json").read_text())
    initial = [R.L.load(p / "ckpt_00000000.pt").state_dict() for p in (shared, mixed)]
    torch.testing.assert_close(*initial, atol=0, rtol=0)
    assert model.cfg["perturb"] == "mask"

    torch.manual_seed(1)
    reference = R.regular_wm.Model(dict(T.MODEL, **SMALL, perturb="mask"))
    optimizers = [torch.optim.AdamW(params, reference.cfg["lr"], weight_decay=0.)
                  for params in (reference.painters(), reference.predictor.parameters())]
    env = R.worlds()
    streams = [T.Stream(env[d], 1, 40, "cpu") for d in ("court", "discs")]
    for _ in range(40):
        for stream in streams:
            stream.step(reference, optimizers)
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), atol=0, rtol=0)
    for actual, expected in zip(opts, optimizers, strict=True):
        torch.testing.assert_close(actual.state_dict(), expected.state_dict(), atol=0, rtol=0)


@pytest.mark.parametrize("first", R.ORDERS)
def test_restore_reproduces_continuous_training_and_rng(tmp_path, first, monkeypatch):
    # Make the training RNG matter even though the normal model is deterministic.
    update = R.L.update
    def step(model, ae, pred, batch):
        torch.rand(4)
        return update(model, ae, pred, batch)
    monkeypatch.setattr(R.L, "update", step)
    old = first.lower()
    new = next(k for k in T.DOMAINS if k != old)
    env = R.worlds()
    torch.manual_seed(1)
    expected = R.L.Model(dict(T.MODEL, **SMALL))
    opts = R.optimizers(expected)
    streams = {d: T.Stream(env[d], 1, 40, "cpu") for d in (old, new)}
    for stream in streams.values():
        for _ in range(40):
            stream.step(expected, opts)
    after = torch.get_rng_state()
    R.life(tmp_path, arm=first, **OPTIONS)
    prefix = tmp_path / f"{first}_s1"
    state = torch.load(prefix / "switch.pt", map_location="cpu", weights_only=True)
    assert state["stream"] == streams[old].record()
    for rate in (0, 10):
        arm = first + str(rate)
        torch.manual_seed(444)
        model, actual = R.life(tmp_path, arm=arm, **OPTIONS)
        assert torch.equal(torch.get_rng_state(), after)
        run = tmp_path / f"{arm}_s1"
        start = R.L.load(run / "ckpt_00000040.pt")
        torch.testing.assert_close(start.state_dict(), state["state"], atol=0, rtol=0)
        info = json.loads((run / "info.json").read_text())
        assert info["switch"] == hashlib.sha256((prefix / "switch.pt").read_bytes()).hexdigest()
        record = json.loads((run / "streams.json").read_text())[new]
        assert record["replaced"] == rate * 18 // 100
        assert all(record[k] == v for k, v in streams[new].record().items())
        if not rate:
            torch.testing.assert_close(model.state_dict(), expected.state_dict(), atol=0, rtol=0)
            for a, b in zip(actual, opts, strict=True):
                torch.testing.assert_close(a.state_dict(), b.state_dict(), atol=0, rtol=0)
    (prefix / "switch.sha256").write_text("bad")
    with pytest.raises(ValueError, match="Damaged"):
        R.life(tmp_path, arm=first+"1", **OPTIONS)
