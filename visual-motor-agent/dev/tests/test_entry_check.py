"""Task 00324. Verify the interruption, four starts and separate transfer decision."""
import numpy as np
import pytest

import entry_check as C


def test_only_action_21_changes_and_its_transformed_page_persists():
    first = np.arange(16, dtype=np.uint8)
    raw, labels, pace, phase, actions = C.U.letters(0, first, C.SEED)
    x, y, p, _, a = C.U.letters(0, first, C.SEED, interrupt=True)
    onset = 147-phase
    np.testing.assert_array_equal(np.flatnonzero(actions != a), [20])
    np.testing.assert_array_equal(np.flatnonzero(labels != y), onset+np.arange(7))
    np.testing.assert_array_equal(np.flatnonzero(pace != p), onset+np.arange(7))
    assert (y[onset:onset+7] == 0).all() and (p[onset:onset+7] == 1).all()
    np.testing.assert_array_equal(raw[:onset], x[:onset])
    interrupted = C.U.cross.NEXT[np.roll(first, 20)]
    np.testing.assert_array_equal(x[onset], C.U.C.pixels(interrupted))
    np.testing.assert_array_equal(x[onset+7], C.U.C.pixels(np.roll(interrupted, 1)))
    assert not np.array_equal(x[onset+7], raw[onset+7])
    lags, groups = C.U.recovery(y, p, np.ones(len(x)-37, bool))
    assert lags[:2] == [-1, 0] and groups[1][0] == -1


def test_prefix_recheck_includes_unchanged_motion_and_detects_bad_actions(tmp_path, monkeypatch):
    first = np.random.default_rng([C.SEED, 0, 0]).permutation(16).astype(np.uint8)
    raw, labels, pace, phase, _ = C.U.letters(0, first, C.SEED)
    x, y, p, _, a = C.U.letters(0, first, C.SEED, interrupt=True)
    patch = dict(frames=x, labels=y, pace=p, actions=a, clips=np.ones((2500, 2)), loss=np.ones((2500, 2)))
    frames = np.concatenate([raw, np.full((500, 64, 64), 9, np.uint8)])
    keys = np.zeros((3000, 2))
    clips = np.zeros_like(keys)
    loss = np.zeros_like(keys)

    def verify(model, f, z, err, workers, count):
        assert count == 7*384 == 42*64
        assert len(f) == 3000 and (f[2500:] == 9).all()
        np.testing.assert_array_equal(f[:2500], x)
        for edited in (z, err):
            assert (edited[:2500] == 1).all() and (edited[2500:] == 0).all()
        return z[:count].copy()

    monkeypatch.setattr(C.U, "verify", verify)
    args = tmp_path, None, frames, clips, loss, keys, labels, pace, 2
    a[20] = 2
    np.savez(tmp_path/"pulse.npz", **patch)
    with pytest.raises(AssertionError):
        C.interrupt(*args)
    a[20] = 0
    np.savez(tmp_path/"pulse.npz", **patch)
    assert C.interrupt(*args) == 147-phase
    np.testing.assert_array_equal(keys, clips)
    np.testing.assert_array_equal(labels, y)
    np.testing.assert_array_equal(pace, p)


def test_entry_replay_never_uses_windows_outside_rotated_stream():
    n = 291
    keys = np.ones((n, 1))
    labels = np.repeat(np.arange(3, dtype=np.uint8), n//3)
    cases = {w: keys[:1] for w in C.U.WORLDS}
    dims = (4, 3, n-37)
    saved = dict(chosen=np.zeros(dims, np.uint8), request=np.zeros(dims, bool),
                 held=np.zeros(dims, bool), sums=np.zeros((4, 3, 3, 1)))
    saved["sums"][:, :, 0] = n-37
    saved["request"][:, :, 0] = True
    saved.update({w: np.zeros((4, 3, 1), np.uint8) for w in C.U.WORLDS})
    C.layout(saved, n, 1, cases)
    loss = np.zeros((n, 2), np.float32)
    for i, start in enumerate(C.STARTS):
        loss.fill(0)
        # The last 31 windows straddle this start, and the first six
        # precede the very first eligible training update.
        loss[(start+np.arange(-31, 6)) % n] = 1
        args = i, keys, loss, .5, cases, saved, labels, labels
        rows = C.replay(*args)
        assert all(row["committed"] == [38, -1, -1] for row in rows.values())
        loss[(start+6) % n] = 1
        with pytest.raises(AssertionError):
            C.replay(*args)


def test_stress_independent_of_all_three_transfer_starts():
    rows = [{m: dict(passed=True) for m in C.METHODS} for _ in range(4)]
    rows[2]["One"]["passed"] = False
    rows[3]["Wait24"]["passed"] = False
    report = C.result(rows)
    assert report["transfer"] == dict(One=False, Wait24=True, Provisional=True)
    assert report["stress"] == dict(One=True, Wait24=False, Provisional=True)
    with pytest.raises(ValueError):
        C.result(rows[:3])
