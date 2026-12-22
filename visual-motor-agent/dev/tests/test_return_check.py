"""Task 00342. Handoff, current writes, pure windows and joint decision."""
import numpy as np
import pytest

import return_check as R


def test_pixel_ratios_never_use_latent_terms_or_skips():
    writer = np.array([0, 3, 0, 2], np.uint8)
    own = np.array([[1, 3], [-1, -1], [1, 1], [100, 1]], np.float32)
    peer = np.array([[100, 2], [-1, -1], [100, 3], [1, 2]], np.float32)
    assert R.ratios(writer, own, peer) == [1.25, 2.]
    peer[0, 1] = -1
    with pytest.raises(ValueError):
        R.ratios(writer, own, peer)


@pytest.mark.parametrize("n", (3, 4))
def test_full_bank_uses_last_preceding_writer_but_cannot_recruit(n):
    old = dict(chosen=np.full(31, n-1, np.uint8), sums=np.tile([32., 0.], (1, n, 1)),
               counts=np.full((1, n), 32), high=np.zeros((1, n), int))
    x = np.array([[1., 0.], [0., 1.], [1., 0.]])
    rec = R.route(x, np.zeros(3, bool), old, (0, 1, 2, 3))
    np.testing.assert_array_equal(rec["chosen"], [n-1, 255, 0])
    assert not rec["held"].any() and not rec["requests"].any()
    np.testing.assert_array_equal(rec["counts"][1], rec["counts"][2])
    applied = R.Q.writes(old["chosen"], rec["chosen"], n)
    np.testing.assert_array_equal(applied, [n-1, n, n])


def test_mixed_uses_previous_31_e_frames_and_counts_updates_without_assuming_pure():
    labels = np.repeat([0, 1], 40).astype(np.uint8)
    chosen = np.zeros(80, np.uint8)
    chosen[36] = 255
    written = np.zeros(80, np.uint8)
    written[36:42] = 3
    report = R.coverage(labels, chosen, written, 3)
    assert report["mixed"]["total"] == 62 and report["mixed"]["updates"] == 60
    assert report["A"]["refused"] == 1 and report["A"]["accepted"] == 8
    assert report["A"]["updates"] == 5 and report["Discs"]["updates"] == 9
    assert report["Discs"]["writes"] == [9, 0, 0]
    assert sum(v["total"] for v in report.values()) == len(chosen)


def test_entry_on_e_can_be_pure_from_first_tick():
    labels = np.full(32, 3, np.uint8)
    report = R.coverage(labels, labels, labels, 4)
    assert report["E"]["total"] == report["E"]["updates"] == 32
    assert report["mixed"]["total"] == 0


def test_early_gate_requires_both_to_collapse_and_late_gate_checks_all_readings():
    ticks = R.SAVES
    assert ticks[:6] == (0, 500, 1000, 2000, 3000, 6000)
    p = dict(A=85., joint=60., D=80., E=80., Discs=45., poison=65.)
    rows = {str(t): {"Key": {"pct": p.copy()}} for t in ticks}
    rows["6000"]["Key"]["pct"]["E"] = 19.
    rows["44000"]["Key"]["pct"].update(Discs=44.9, A=82.)
    n = 48000
    record = {"chosen": np.zeros(n, np.uint8)}
    labels = np.tile(np.repeat(np.arange(4), 1000), 12)
    states = dict.fromkeys(ticks, (np.zeros((3, 2)), None, np.zeros(3, int)))
    branch = R.summarize(rows, states, record, record["chosen"], labels, ticks)
    assert branch["collapsed"] and not branch["sustained"] and branch["failed"] == [44000]
    assert branch["worst_drop"]["A"] == dict(tick=44000, points=3.)
    arms = dict.fromkeys(R.ARMS, branch)
    assert not R.decision(arms, 6000)["proceed"]
    with pytest.raises(ValueError):
        R.decision(arms, 48000)
    arms["Four"] = dict(collapsed=False, sustained=True)
    assert R.decision(arms, 48000)["advance"]
