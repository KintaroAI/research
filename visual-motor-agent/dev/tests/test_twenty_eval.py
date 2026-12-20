"""Independent checks of full-scene routing, feedback and reassignment."""
import json
from types import SimpleNamespace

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


@pytest.mark.parametrize("arm,end,seed", [
    ("Twenty", 60000, 1), ("Random", 60000, 1), ("Random", 480000, 1),
    ("Twenty", 480000, 1), ("Solo", 480000, 1), ("Random", 480000, 2),
])
def test_both_budgets_write_and_verify_separate_rollouts(tmp_path, monkeypatch, arm, end, seed):
    """Keep the four recordings and six assignments but use two synthetic starts on CPU."""
    monkeypatch.setattr(A, "STARTS", 2)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda t: t)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "cpu fixture")
    monkeypatch.setattr(A.E, "observed", lambda exam: exam.frames)
    monkeypatch.setattr(A.E.S, "score", lambda *args: {})

    def recording(s, p):
        pixels = np.full((2, 24, 64, 64), (s+p) % 20, np.uint8)
        pixels[1] += 4
        return SimpleNamespace(frames=pixels, perm=p)

    monkeypatch.setattr(A.E.W, "exam", recording)
    reference = tmp_path / f"Dense_s{seed}"
    reference.mkdir()
    inputs = [A.E.T.C.T.digest(recording(s, p).frames) for s in A.E.W.OPEN_SEEDS for p in range(6)]
    (reference / "exam.json").write_text(json.dumps(dict(inputs=inputs)))
    folder = tmp_path / f"{arm}_s{seed}"
    folder.mkdir()
    loaded = []

    def load(path, previous, name, run_seed, tick, device):
        assert path == folder and (name, run_seed) == (arm, seed)
        loaded.append(tick)
        if name == "Solo":
            return TinyCodec(), [Delta(1)], None
        return TinyCodec(), [Delta(j) for j in range(20)], gate

    monkeypatch.setattr(A.M, "load", load)
    streams = {key: np.full((500, 64, 64), i, np.uint8) for i, key in enumerate(("switch", "shades"))}
    monkeypatch.setattr(A.V, "streams", lambda _: streams)
    trace = A.continuous
    monkeypatch.setattr(A, "continuous", lambda *args: trace(*args[:-1], "cpu"))
    # Original vm-00214 callers do not pass --end.
    budget = {} if end == 60000 else dict(end=end)
    for verify in (False, True):
        A.evaluate(tmp_path, tmp_path, arm, seed, None, verify, **budget)
    ticks = ([20000, *range(35000, 60001, 5000)] if end == 60000
             else [120000, 240000, 360000, *range(455000, 480001, 5000)])
    assert loaded == ticks * 2
    assert json.loads((folder / "verify.json").read_text())["ticks"] == ticks
    assert {p.name for p in folder.glob("forecast_*")} == {f"forecast_{t}.npz" for t in ticks}
    with np.load(folder / f"routes_{end}.npz") as result:
        assert result["ids"].shape == result["gains"].shape == (4, 6, 2, 4, 1 if arm == "Solo" else 2)
    draws = range(4) if arm != "Solo" else ()
    assert {p.name for p in folder.glob("shuffle_*")} == {f"shuffle_{end}_{d}.npz" for d in draws}
    assert (folder / "source.npy").exists() == (arm != "Solo")
    movie = folder / f"movie_{end}.npy"
    assert movie.exists() == (seed == 1)
    if seed == 1:
        with np.load(folder / f"forecast_{end}.npz") as f:
            np.testing.assert_array_equal(np.load(movie)[:, [7, 15, 31]], f["images"][0, 3])
    prefix = f"{arm}_" if end == 480000 else ""
    names = {f"{prefix}{key}.npz" for key in streams} if seed == 1 and arm != "Solo" else set()
    assert {p.name for p in tmp_path.glob("*.npz")} == names
