"""Task 00207. Exercise the independent checker without training any models."""
import hashlib
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import cadence as C
import cadence_check as V


@pytest.mark.parametrize("d,seed", [("court", 1), ("discs", 2)])
def test_tape_and_replay_corruption(tmp_path, d, seed):
    n = 135
    C.T.prepare(tmp_path, d, seed, n)
    path = tmp_path / "tapes" / f"{d}_s{seed}"
    frames, draws = (np.load(path / f"{key}.npy") for key in ("frames", "starts"))
    starts = V.replay(seed, n)
    success = V.paddle_hits(seed, n) if d == "court" else np.zeros(n, bool)
    meta = V.read(path / "meta.json")
    reference = meta["record"]
    assert V.check_tape(path, reference, starts, success) == reference
    np.testing.assert_array_equal(draws[:, 0], np.arange(len(draws)))
    assert (draws >= 0).all() and (draws[:, 1:] <= draws[:, :1]).all()
    # Forging metadata cannot hide an incorrect pulse.
    wrong = success.copy()
    wrong[37] = ~wrong[37]
    np.save(path / "success.npy", wrong)
    changed = dict(meta, count=int(wrong.sum()), success=hashlib.sha256(wrong).hexdigest())
    (path / "meta.json").write_text(json.dumps(changed))
    with pytest.raises(AssertionError):
        V.check_tape(path, reference, starts, success)
    np.save(path / "success.npy", success)
    (path / "meta.json").write_text(json.dumps(meta))
    frames[-1, -1, -1] ^= 1
    np.save(path / "frames.npy", frames)
    with pytest.raises(ValueError, match="hashes"):
        V.check_tape(path, reference, starts, success)
    draws[0, 7] = 1
    np.save(path / "starts.npy", draws)
    with pytest.raises(AssertionError):
        V.check_tape(path, reference, starts, success)


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("arm", ["Tick", "Short", "Long", "Balance"])
def test_schedule_and_delayed_pulses(seed, arm):
    hits = np.zeros(40000, bool)
    hits[[30, 31, 1487, 1488, 1999, 2000, 39487, 39488]] = True
    times, rows = V.events(arm, seed, hits)
    assert len(rows) == 2 * (len(hits) - 31)
    plan = list(C.plan(C.BLOCKS[arm], seed, len(hits)))
    expected = [(i, d, n+1) for i, (d, n) in enumerate(plan, 1) if n >= 31]
    np.testing.assert_equal(np.column_stack((times, rows[:, :2])), expected)
    if arm != "Short":
        assert not rows[:, 2:].any()
        return
    assert not rows[rows[:, 0] == 1, 2:].any()
    court = rows[rows[:, 0] == 0]
    np.testing.assert_equal(court[court[:, 2] == 1, 1], [32, 1488, 1489, 2000, 2001, 39488, 39489])
    np.testing.assert_equal(court[court[:, 3] == 1, 1], [544, 2000, 2001, 2512, 2513, 40000])
    np.testing.assert_array_equal(court[:, 2:], [C.flags(hits, n) for n in range(31, len(hits))])
    # A court success immediately before a pause resumes on the correct local update.
    t = times[rows[:, 0] == 0]
    assert t[2512 - 32] - t[2000 - 32] == 2512


def test_metric_counts_and_order(tmp_path):
    hits = np.zeros(4000, bool)
    hits[[70, 1850, 3200]] = True
    ticks, events = V.events("Short", 1, hits)
    np.save(tmp_path / "events.npy", events)
    rows = []
    for t in range(1000, 8001, 1000):
        n = int((ticks <= t).sum())
        rows.append(dict(step=t, updates=n, time=t/100, losses=[.1, .2, .3], peak_bytes=1024,
                         reward=int(events[:n, 2].sum()), control=int(events[:n, 3].sum())))
    path = tmp_path / "metrics.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert V.check_events(tmp_path, "Short", 1, hits) == rows[-1]
    rows[1]["control"] += 1
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="pulses"):
        V.check_events(tmp_path, "Short", 1, hits)
    # Keep the same number of pulses, change one timestamp.
    events[:, 3] = np.roll(events[:, 3], 1)
    np.save(tmp_path / "events.npy", events)
    with pytest.raises(AssertionError):
        V.check_events(tmp_path, "Short", 1, hits)


def test_optimizer_and_activity_invariants():
    m = V.L.Model(dict(V.MODEL, code=4, depth=2, d_model=16, layers=1, heads=2))
    optimizers = []
    for params in (m.painters(), list(m.predictor.parameters())):
        group = dict(lr=.0003, weight_decay=0., betas=(.9, .999), eps=1e-8, amsgrad=False,
                     maximize=False, capturable=True, fused=True, params=list(range(len(params))))
        state = {j: dict(step=torch.tensor(239938.), exp_avg=torch.ones_like(p),
                         exp_avg_sq=torch.ones_like(p)) for j, p in enumerate(params)}
        optimizers.append(dict(param_groups=[group], state=state))
    V.check_optimizers(optimizers, m, 239938)
    with pytest.raises(ValueError, match="step"):
        V.check_optimizers(optimizers, m, 239939)
    optimizers[1]["state"][0]["exp_avg_sq"].fill_(-1.)
    with pytest.raises(ValueError, match="Negative"):
        V.check_optimizers(optimizers, m, 239938)
    power = torch.arange(1, 6*768+1, dtype=torch.float32).view(6, 768)
    rms = power.sqrt()
    row = dict(activity_cv=(rms.std(1) / rms.mean(1)).tolist())
    V.check_activity(power, row)
    with pytest.raises(AssertionError):
        V.check_activity(power, dict(activity_cv=[1.]*6))
    with pytest.raises(ValueError, match="activity"):
        V.check_activity(power, {})


def test_tick_filter_and_checkpoint_corruption(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "CYCLES", (160000,))
    model = torch.nn.Linear(2, 2, bias=False)
    model.cfg = dict(test=True)
    views = ("Live", "H1000")
    for view in views:
        (tmp_path / view).mkdir()

    def save(view, step, x):
        payload = dict(cfg=model.cfg, state=dict(weight=x.float().reshape(2, 2)))
        torch.save(payload, tmp_path / view / f"ckpt_{step:08d}.pt")
        return payload["state"]

    live = torch.tensor([1., 2., 3., 4.])
    start = torch.tensor([-.3, .7, .02, 1.2], dtype=torch.float64)
    final = start.lerp(live.double(), C.rate(1000))
    save("Live", 159999, live-.01)
    save("H1000", 159999, start)
    save("H1000", 160000, final)
    bundle = dict(averages=dict(H1000=final), state=save("Live", 160000, live))
    V.check_snapshots(tmp_path, model, 1, views, bundle)
    save("H1000", 159999, start + .0001)
    with pytest.raises(ValueError, match="one-update"):
        V.check_snapshots(tmp_path, model, 1, views, bundle)
    save("H1000", 159999, start)
    bundle["averages"]["H1000"] = final + .0001
    with pytest.raises(ValueError, match="Final state"):
        V.check_snapshots(tmp_path, model, 1, views, bundle)
    (tmp_path / "Live/ckpt_00159999.pt").unlink()
    with pytest.raises(ValueError, match="paths"):
        V.check_snapshots(tmp_path, model, 1, views, bundle)
