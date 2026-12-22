"""Task 00332. Validate the carried seam, frozen decisions and retention criteria."""
import json

import numpy as np
import pytest

import absence_check as C


def test_keys_use_only_the_24_inputs_including_last_partial_batch():
    clips = np.random.default_rng(3).normal(size=(137+28, 64, 4, 4)).astype(np.float32)
    ids = np.arange(137)[:, None]+4*np.arange(6)
    actual = np.stack(list(C.features(clips, 137)))
    np.testing.assert_allclose(actual, C.S.lag(clips[ids]), rtol=1.e-11, atol=1.e-11)
    clips[-8:] *= 2
    np.testing.assert_array_equal(np.stack(list(C.features(clips, 137))), actual)


def test_resume_keeps_previous_writer_and_familiarity_then_records_current_key():
    old = dict(sums=np.array([[[1., 0.], [1., 0.], [0., 1.]]]), counts=np.ones((1, 3), int),
               chosen=np.array([1], np.uint8))
    flags = np.array([False, True, False])
    keys = np.array([[1., 0.], [1., 0.], [1., 0.]])
    high = np.array([0, 0, 1])
    record = C.continue_router(keys, flags, old, high, (0, 1, 3))
    np.testing.assert_array_equal(record["chosen"], [1, 2, 0])
    np.testing.assert_array_equal(record["counts"], [[1, 1, 1], [1, 2, 1], [2, 2, 2]])
    np.testing.assert_array_equal(record["high"], [[0, 0, 1], [0, 0, 1], [0, 0, 2]])
    np.testing.assert_array_equal(record["sums"][0], old["sums"][-1])
    np.testing.assert_array_equal(high, [0, 0, 1])


def test_seam_counts_first_31_mixed_windows_and_d_writes_in_both_directions():
    labels = np.repeat([2, 1], 40).astype(np.uint8)
    mixed = C.classify(labels)
    np.testing.assert_array_equal(np.flatnonzero(mixed), np.r_[0:31, 40:71])
    writes = np.zeros(80, np.uint8)
    writes[[0, 30, 31, 40, 70, 71]] = 1
    writes[70] = 3
    assert C.attribution(writes, labels, mixed) == dict(A=1, Discs=1, into_A=2, into_Discs=1)
    labels[0] = 0
    with pytest.raises(ValueError):
        C.classify(labels)


def test_pause_crosses_the_seam_without_reset():
    history = np.repeat([2, 1], [20, 11]).astype(np.uint8)
    now = np.repeat([1, 0], [21, 32]).astype(np.uint8)
    writes = C.masks(history, now)
    np.testing.assert_array_equal(writes["All"], now, strict=True)
    np.testing.assert_array_equal(np.flatnonzero(writes["Steady"] != 3), [20, 52])
    assert writes["Steady"].dtype == np.uint8


def test_checkpoint_counts_resume_exactly_and_reject_changed_idle_moments(tmp_path):
    start = np.ones((3, 1), np.float32), np.zeros((3, 2, 1), np.float32), np.array([300, 500, 900])
    writes = np.array([3, 1, 1, 0], np.uint8)
    ids = np.array([5])

    def save(t, m):
        clocks = start[2]+np.bincount(writes[:t], minlength=4)[:3]
        np.savez(tmp_path/f"{t}.npz", indices=ids, values=start[0], moments=m, steps=clocks)

    args = tmp_path, writes, ids, start, (0, 1, 4)
    for t in args[-1]:
        save(t, start[1])
    assert C.checkpoints(*args)[4][2].tolist() == [301, 502, 900]
    bad = start[1].copy()
    bad[2, 0] = .1
    save(4, bad)
    with pytest.raises(AssertionError):
        C.checkpoints(*args)


def test_replay_includes_first_completed_window_and_splits_exactly_at_500(monkeypatch):
    states = {500: (np.array([1]),), 1000: (np.array([2]),)}

    def replay(codec, net, base, ids, initial, frames, slots, costs, split, lr):
        assert split == 500 and lr == .0003
        np.testing.assert_array_equal(frames, np.arange(-30, 1001))
        assert len(slots) == len(costs) == 1000
        return states[500], states[1000]
    monkeypatch.setattr(C.T, "replay", replay)
    C.replay(None, None, None, None, None, np.arange(-30, 1500), np.zeros(1500),
             np.zeros((1500, 2)), states)


def test_early_loss_is_reported_and_late_floor_or_forced_loss_vetoes():
    def row(key, forced, joint=60, food=45):
        return dict(auto=dict(D=key, joint=joint, Discs=food), forced=[{}, dict(D=forced), {}],
                    suffix=dict(D=20), passed=key >= 80 and food >= 45 and joint >= 60)
    rows = {str(t): row(86, 87) for t in C.SAVES}
    rows["0"] = row(88, 89)
    rows["96000"] = row(70, 75)
    trial = C.retention(rows)
    assert trial["advance"] and trial["failed_any"] == [96000]
    assert trial["worst_drop"]["key"] == dict(tick=96000, points=18)
    rows["120000"] = row(86, 86.99)
    rows["192000"] = row(85.99, 87)
    rows["240000"] = row(88, 89, food=44.99)
    trial = C.retention(rows)
    assert not trial["advance"] and trial["failed"] == [120000, 192000, 240000]
    assert trial["floor_failed"] == [96000, 240000]


def test_reuse_is_bound_to_all_four_files_and_auditor_version(tmp_path):
    files = ["selection.npz", "500.npz", "test_500.npz", "test_500.json"]
    for name in files:
        (tmp_path/name).write_bytes(b"original")
    key = C.signature(tmp_path, 500, "v1")
    assert C.signature(tmp_path, 500, "v2") != key
    for name in files:
        (tmp_path/name).write_bytes(b"changed")
        assert C.signature(tmp_path, 500, "v1") != key
        (tmp_path/name).write_bytes(b"original")
    row = dict(d_age=[1, 5], key=98.1)
    stored = json.loads(json.dumps(C.seal(row, key)))
    assert C.seal(stored["row"], key) == stored
    stored["row"]["d_age"][0] = 2
    assert C.seal(stored["row"], key) != stored


def test_age_counts_cover_every_d_letter():
    ages = {str(i): dict(all=dict(total=2048, D=i*3)) for i in range(7)}
    data = dict(pairs=dict(ages=ages), D=dict(correct=63))
    assert C.ages(data) == [0, 3, 6, 9, 12, 15, 18]
    data["D"]["correct"] = 62
    with pytest.raises(ValueError):
        C.ages(data)


def test_cached_check_uses_matching_inputs_and_rechecks_after_selection_change(tmp_path, monkeypatch):
    folder = tmp_path/"Steady"
    folder.mkdir()
    ids = np.arange(2)
    np.savez(folder/"0.npz", indices=ids, values=np.ones((3, 2)))
    np.savez(folder/"test_0.npz", mock=np.arange(2))
    ages = {str(i): dict(all=dict(total=2048, D=i)) for i in range(7)}
    data = dict(pairs=dict(ages=ages), D=dict(correct=21))
    (folder/"test_0.json").write_text(json.dumps(dict(Key=data, Auto=data, Second=data)))
    calls = []

    def run(slot):
        np.savez(folder/"selection.npz", **{w+"_route": np.array([[slot]]) for w in C.S.WORLDS})
        return reader.check(folder, 0)

    monkeypatch.setattr(C.W, "targets", lambda: {})
    monkeypatch.setattr(C.V, "probe_inputs", lambda model: {})
    monkeypatch.setattr(C.P, "probe", lambda *args: calls.append("probe"))
    monkeypatch.setattr(C.W, "reading", lambda path, data, key, *args: dict(d=int(key["D"][0])))
    reader = C.Readings(None, {}, ids, dict(sha256="source"), tmp_path/"cache")
    row = run(0)
    assert row["d_age"] == row["forced_age"] == row["suffix_age"] == list(range(7))
    assert reader.check(folder, 0) == row and calls == ["probe"]
    assert run(2)["d"] == 2 and calls == ["probe", "probe"]


def test_summary_distinguishes_isolation_from_interference():
    def trial(written):
        rows = {str(t): dict(auto=dict(D=90, joint=84, Discs=55), forced=[{}, dict(D=90), {}],
                             suffix=dict(D=90), passed=True) for t in C.SAVES}
        return C.summarize(rows, written, proposals, labels)

    labels = np.repeat([2, 1], 40).astype(np.uint8)
    proposals = np.zeros_like(labels)
    proposals[[0, 7, 66, 77]] = 1
    result = trial(proposals)
    assert result["advance"] and not result["isolated"]
    assert result["d_proposals"] == result["d_writes"] == 4
    applied = proposals.copy()
    applied[applied == 1] = 3
    result = trial(applied)
    assert result["advance"] and result["isolated"] and result["d_proposals"] == 4
    assert result["d_writes"] == 0 and result["updates"] == 76
    assert result["pure"][-1] == 1 and result["mixed"][-1] == 3
