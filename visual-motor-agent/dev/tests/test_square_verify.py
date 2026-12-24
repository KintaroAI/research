"""Task 00426. CPU fixtures for square observation rendering and the Fresh branch."""
import json

import numpy as np
import pytest
import torch

import command_schedule as plan
import cursor_world
import square_train as train
import square_verify as check
import square_world as world


def test_schedule_and_rules():
    assert check.ARMS == (*world.FULL, "Fresh")
    for name in check.ARMS:
        n = check.schedule(name)
        assert world.SCHEDULE[name] == check.Q.SAVES[n]
        assert check.Q.AUDIT[n] == plan.AUDIT[n]
        assert check.Q.REPLAY[n] == plan.STEPS[n]
        assert check.Q.START[n] == (100000 if name == "Fresh" else 0)
    assert check.Q.rate("Ordinary") == check.Q.rate("Fresh") == 3e-5
    with pytest.raises(ValueError, match="training arm"):
        check.schedule("Mixed")


def test_pixel_permutations_span_both_streams():
    # The verifier samples in chunks with a different shape and inverts each permutation.
    expected = world.lights(112000, 42601)
    rebuilt = check.lights(len(expected))
    assert check.digest(rebuilt) == "44c261f1af1fdec42a00a0374aa1e1b336baa8667dcfd518d098754a86138893"
    np.testing.assert_array_equal(rebuilt, expected)
    assert ((rebuilt == 225).sum((2, 3)) == 48).all()
    assert ((rebuilt == 48).sum((2, 3)) == 16).all()
    assert not np.array_equal(rebuilt[100000], rebuilt[0])


def test_all_clips_are_reused_with_their_own_noise_and_resets():
    table = check.boards()
    np.testing.assert_array_equal(table, world.boards().reshape(1296, 64, 64))
    first = cursor_world.demonstrations(91, 42202)
    back = cursor_world.demonstrations(37, 42203)
    demos = np.vstack((first, back))
    commands = np.vstack((check.V.build(first), check.V.build(back)))
    ids, lights = check.indices(commands), world.lights(len(demos), 42601)
    actual = np.vstack((train.C.windows(first), train.C.windows(back)))
    np.testing.assert_array_equal(commands, actual)
    native_ids = train.indices(actual)
    native_table = train.render(world.boards().reshape(1296, 64, 64), actual[:, 6], lights)
    np.testing.assert_array_equal(native_ids, ids)
    assert ids.shape == (len(demos), 8) and ids.dtype == np.int64
    seen = set()
    for i, (cursor, target, after, reset) in enumerate(demos.astype(int)):
        if reset:
            context = [int(cursor*36+target)]*6
            frames = np.repeat(world.draw(cursor, target)[None], 24, axis=0)
        letter = cursor_world.teacher(cursor, target)
        seen.add(letter)
        moved = cursor_world.move(cursor, letter)
        signal = world.signal(cursor, target, letter, lights[i])
        outcome = np.repeat(world.draw(moved, after)[None], 4, axis=0)
        full = np.concatenate((frames, signal, outcome))
        expected = context+[1296+i, moved*36+after]
        np.testing.assert_array_equal(ids[i], expected)
        np.testing.assert_array_equal(check.render(i, commands, table, lights), full)
        np.testing.assert_array_equal(native_table[native_ids[i]].reshape(32, 64, 64), full)
        context, frames = expected[2:], full[8:]
    assert seen == set("UDLRC")
    # A changed command in a history must be detected even when its ID is in range.
    i, j = np.argwhere(commands[:, :6] >= 1296)[0]
    commands[i, j] ^= 1
    with pytest.raises(ValueError, match="different decision"):
        check.indices(commands)


def test_motion_boundary_has_exactly_31_square_frames_or_none():
    tape = np.arange(-30, 600)
    for t in (100001, 100006, 100032, 100500):
        mixed = check.Q.window(t, "Ordinary", None, None, None, tape)
        fresh = check.Q.window(t, "Fresh", None, None, None, tape)
        for arm, clip in (("Ordinary", mixed), ("Fresh", fresh)):
            begin = train.base.motion_start(t, arm)
            np.testing.assert_array_equal(clip, tape[begin:begin+32])
        assert np.array_equal(fresh, mixed+31)
        assert (mixed <= 0).sum() == max(0, 100032-t)
        assert (fresh > 0).all()


def fixture(folder, width):
    for name in ("weights", "optimizer"):
        (folder/name).mkdir(parents=True)
    initial = folder.name == "Ordinary"
    for t in ((100000,) if initial else check.Q.SAVES[408]):
        w = np.linspace(-.1, .1, width, dtype=np.float32)+np.float32(t*1e-6)
        np.save(folder/"weights"/f"{t}.npy", w)
        state = dict(tick=t, steps=t, sha256=check.digest(w))
        (folder/f"state_{t}.json").write_text(json.dumps(state))
    for t in ((100000,) if initial else check.Q.AUDIT[408]):
        w = np.linspace(-.1, .1, width, dtype=np.float32)+np.float32(t*1e-6)
        np.savez(folder/"optimizer"/f"{t}.npz", weights=w, m=w/5, v=w*w,
                 steps=np.asarray(t, np.int32))


def test_branch_requires_ordinary_moments_and_weights(tmp_path, monkeypatch):
    for module in (check.R, check.V):
        monkeypatch.setattr(module, "WIDTH", 32)
    fixture(tmp_path/"Ordinary", 32)
    branch = tmp_path/"Fresh"
    fixture(branch, 32)
    check.check_branch(branch)
    path = branch/"optimizer/100000.npz"
    with np.load(path) as f:
        opt = dict(f)
    opt["m"][0] = -0.0
    np.savez(path, **opt)
    with pytest.raises(ValueError, match="branch m"):
        check.check_branch(branch)


def test_metadata_rejects_wrong_signal_seed(tmp_path):
    folder = tmp_path/"Fresh"
    fixture(folder, 32)
    codec = type("Codec", (), {"cfg": {"clip": 4}})()
    info = dict(number=411, arm="Fresh", initial=check.R.INITIAL[0], resumed=100000,
                model=codec.cfg, width=check.R.WIDTH, k=check.R.WIDTH, lr=3e-5,
                seed=41801, light_seed=42601, frames=check.R.FRAMES,
                vision=check.V.shared_vision.SHA256, saves=list(check.Q.SAVES[408]),
                optimizer=list(check.Q.AUDIT[408]))
    path = folder/"info.json"
    path.write_text(json.dumps(info))
    check.metadata(folder, codec, torch.device("cpu"))
    path.write_text(json.dumps(dict(info, light_seed=42602)))
    with pytest.raises(ValueError, match="light_seed"):
        check.metadata(folder, codec, torch.device("cpu"))
