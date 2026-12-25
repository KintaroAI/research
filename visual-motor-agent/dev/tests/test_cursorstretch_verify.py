"""Task 00447. Reject resets, shifted histories, schedule restarts and altered actions."""
import json

import numpy as np
import pytest

import cursorstretch_verify as audit
import cursorteach_verify
from cursor_world import demonstrations
from cursorstretch_examples import batch


def test_rendered_first_window_keeps_history_across_a_cut():
    rows = demonstrations(40, 42202)
    blocks = audit.practice_audit.blocks(rows)
    lights = audit.practice_audit.S.lights(len(rows))
    records = audit.demo_history(rows, blocks)
    cut = next(t for t in range(3, len(rows)) if not rows[t-2:t+1, 3].any())
    frames, index = batch(rows, blocks, lights, cut, cut+1)
    args = audit.Table(), records["before"], records["after"], records["reset"]
    clip = audit.window(cut+1, *args, None, records["actions"], lights)
    np.testing.assert_array_equal(clip, frames[index[0]])
    assert not np.array_equal(clip[:8], clip[16:24])
    blocks[cut, 0] = (int(blocks[cut, 0])+1) % 36
    with pytest.raises(ValueError, match="continuity"):
        audit.demo_history(rows, blocks)


def small_width(monkeypatch):
    for module in (audit, audit.cold, cursorteach_verify):
        monkeypatch.setattr(module, "WIDTH", 2)


def save_parent(folder, tick, w):
    for key in ("weights", "teacher", "optimizer"):
        (folder/key).mkdir(exist_ok=True, parents=True)
    np.save(folder/f"weights/{tick}.npy", w)
    np.save(folder/f"teacher/{tick}.npy", w/2)
    values = dict(weights=w, m=w/4, v=w/8, steps=np.int64(tick))
    np.savez(folder/f"optimizer/{tick}.npz", **values)
    return values


def test_resume_binds_student_moments_clock_and_distinct_teacher(tmp_path, monkeypatch):
    small_width(monkeypatch)
    parent, out = tmp_path/"prior", tmp_path/"new"
    rel = "demos/Mean"
    w = np.array([.2, .4], np.float32)
    save_parent(parent/rel, 100000, w)
    files = {str(path.relative_to(parent)): audit.digest(path.read_bytes())
             for path in (parent/rel).glob("*/*")}
    folder = out/rel
    values = save_parent(folder, 100000, w)
    args = out, parent, files, "Mean", True
    state, ref, source = audit.starts(*args)
    assert source == audit.PARENT
    np.testing.assert_array_equal(state["weights"], w)
    np.testing.assert_array_equal(ref, w/2)
    for key, bad in (("steps", np.int64(0)), ("m", w*0), ("v", w*0), ("weights", -w)):
        np.savez(folder/"optimizer/100000.npz", **dict(values, **{key: bad}))
        with pytest.raises(ValueError, match="Adam"):
            audit.starts(*args)
    save_parent(folder, 100000, w)
    np.save(folder/"teacher/100000.npy", w)
    with pytest.raises(ValueError, match="teacher transfer"):
        audit.starts(*args)


def test_play_inherits_500k_and_keeps_both_networks(tmp_path, monkeypatch):
    small_width(monkeypatch)
    folder, play = tmp_path/"demos/Ramp", tmp_path/"arms/Ramp"
    w = np.array([1., .7], np.float32)
    save_parent(folder, 100000, -w)
    save_parent(folder, 500000, w)
    save_parent(play, 0, w)
    args = tmp_path, None, None, "Ramp", False
    state, _, source = audit.starts(*args)
    assert source == audit.digest((folder/"optimizer/500000.npz").read_bytes())
    assert (state["steps"] == 500000).all()
    np.save(play/"teacher/0.npy", w)
    with pytest.raises(ValueError, match="teacher transfer"):
        audit.starts(*args)
    np.save(play/"weights/0.npy", -w)
    with pytest.raises(ValueError, match="student transfer"):
        audit.starts(*args)


def test_inherited_prefix_and_late_reward_schedule(tmp_path, monkeypatch):
    parent, folder = tmp_path/"original", tmp_path/"demos/Reward"
    monkeypatch.setattr(audit, "START", 4)
    monkeypatch.setattr(audit, "END", 10)
    folder.mkdir(parents=True)
    prior = parent/"demos/Reward/stream.npz"
    prior.parent.mkdir(parents=True)
    hits = np.array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0], bool)
    data = dict(errors=np.full((10, 3), .02, np.float32), teacher_loss=np.ones((10, 2), np.float32),
                penalty=np.array([.1, .1, .1, .1, 1., .1, .1, .1, .1, 1.], np.float32))
    np.savez(prior, **{k: v[:4] for k, v in data.items()})
    args = folder, parent, {"demos/Reward/stream.npz": audit.digest(prior.read_bytes())}, hits, None, False
    np.savez(folder/"stream.npz", **data)
    audit.records(*args)
    for key in ("teacher_loss", "errors", "penalty"):
        bad = data[key].copy()
        bad[4 if key == "penalty" else 3] *= .5
        np.savez(folder/"stream.npz", **dict(data, **{key: bad}))
        with pytest.raises(ValueError, match="inherited|penalty"):
            audit.records(*args)


@pytest.mark.parametrize("demo", [True, False])
def test_settings_cover_learning_rate_clock_and_schedule(tmp_path, demo):
    folder = tmp_path/"Ramp"
    folder.mkdir()
    hashes = dict(teach="rows", blocks="tiles", lights="lamps")
    meta = dict(number=432, arm="Ramp", device="RTX 3090", vision=audit.V.shared_vision.SHA256,
                parent="source", teacher_rate=.0001, penalty=.571546, hit_penalty=.571546, length=0)
    if demo:
        meta.update(ticks=list(audit.DEMOS), updates=400000, clock=500000, seed=23301,
                    light_seed=42601, lr=.00003, **hashes)
    else:
        meta.update(ticks=list(audit.PLAY), updates=500000, clock=1000000, seed=43701,
                    light_seed=43702, lr=.000003, alpha=.18, half_life=4)
    args = folder, demo, "source", hashes
    path = folder/"info.json"
    path.write_text(json.dumps(meta))
    audit.settings(*args)
    for key in ("ramp", "teacher_rate", "clock", "updates", "parent", "lr", "lights", "alpha"):
        path.write_text(json.dumps(dict(meta, **{key: 0})))
        with pytest.raises(ValueError, match="settings"):
            audit.settings(*args)


def test_play_actions_and_losses_rebuilt_from_patch_means():
    raw = np.random.default_rng(2).random((44, 4, 5, 8, 8), dtype=np.float32)
    data = audit.trajectory(raw.mean((1, 3, 4), dtype=np.float64), "Explorer")
    signals = audit.lights(len(raw))
    data.update(squares=raw, errors=np.full((len(raw), 3), .3, np.float32))
    audit.play_stream(data, signals)
    for key in ("actions", "before", "after", "familiarity", "reset", "update", "errors"):
        bad = data[key].copy()
        if key == "actions":
            bad[4] = b"?"
        elif key == "errors":
            bad[4, 1] = 0
        elif bad.dtype == np.bool_:
            bad[4] = not bad[4]
        else:
            bad[4] += 1
        with pytest.raises(ValueError, match="play|Pixel"):
            audit.play_stream(dict(data, **{key: bad}), signals)


@pytest.mark.parametrize("demos", [True, False])
def test_phase_snapshots_distinguish_ticks_from_cumulative_adam_age(tmp_path, monkeypatch, demos):
    small_width(monkeypatch)
    folder = tmp_path/"Reward"
    for key in ("teacher", "weights", "optimizer"):
        (folder/key).mkdir(parents=True)
    ticks, saves, base = ((audit.DEMOS, audit.DEMO_AUDIT, 0) if demos
                          else (audit.PLAY, audit.AUDIT, 500000))
    pulse = 100020 if demos else 20
    for t in {*ticks, *saves, pulse}:
        weights = np.array([t, t+1], np.float32)
        np.save(folder/f"teacher/{t}.npy", -weights)
        if t in saves or t == pulse:
            path = folder/"pulse.npz" if t == pulse else folder/f"optimizer/{t}.npz"
            np.savez(path, weights=weights, m=weights, v=weights, steps=np.int64(base+t))
        if t in ticks:
            np.save(folder/f"weights/{t}.npy", weights)
            marker = dict(tick=t, sha256=audit.digest(weights))
            (folder/f"state_{t}.json").write_text(json.dumps(marker))
    audit.snapshots(folder, demos)
    path = folder/"pulse.npz"
    with np.load(path) as old:
        data = dict(old)
    np.savez(path, **dict(data, steps=np.int64(pulse+100000)))
    with pytest.raises(ValueError, match="Adam age"):
        audit.snapshots(folder, demos)
    np.savez(path, **data)
    np.save(folder/f"teacher/{pulse}.npy", data["weights"])
    with pytest.raises(ValueError, match="copied"):
        audit.snapshots(folder, demos)
