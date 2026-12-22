import numpy as np
import pytest

import joint_check as J


def test_old_ids_and_update_clock():
    ids = J.replay_ids(96, 1)
    assert ids[:12] == [108, 1274, 996, 1678, 1574, 1742, 1128, 1730, 1828, 1370, 850, 782]
    assert len(set(ids)) == 96 and all(i in range(0, 1920, 2) for i in ids)
    assert J.replay_ids(48, 8) == ids[:6]
    for stride in (1, 2, 4, 8, 16):
        for t in (*J.TIMES, J.CONFIRM):
            windows = t//500*469
            assert J.inserted(windows, stride) == len(range(0, windows, stride))
    assert J.inserted(469, 8) == 59
    assert J.inserted(48*469, 8) == 2814


def test_first_window_order_across_d_episodes(monkeypatch):
    monkeypatch.setattr(J.B, "frames", lambda kind, i, tape: 500*i+np.arange(500))
    ids = [10, 14]
    new = -np.arange(500)
    for n, expected in [(0, 5000), (8, 5001), (468*8, 5468), (469*8, 7000)]:
        np.testing.assert_array_equal(J.next_input(n, 8, ids, new), expected+np.arange(32))
    np.testing.assert_array_equal(J.next_input(469, 8, ids, new), new[:32])


def test_archive_rejects_video_mismatch(tmp_path):
    path = tmp_path/"500.npz"
    data = {k: np.zeros(shape, np.uint8) for k, shape in J.SHAPES.items()}
    np.savez(path, **data)
    J.archive(path)
    for key, idx in (("D_video", (5, 6)), ("A_video", (2, 6)), ("Discs_video", 7)):
        data[key][idx] = 1
        np.savez(path, **data)
        with pytest.raises(AssertionError):
            J.archive(path)
        data[key][idx] = 0


def row(joint=8010, d=11469, food=922):
    return dict(A=dict(total=14336, correct=11400), D=dict(total=14336, correct=d),
                Discs=dict(food=dict(n=2048, hits=food)), pairs=dict(disagree=dict(total=13349, both=joint)))


@pytest.mark.parametrize("miss", [row(joint=8009), row(d=11468), row(food=921)])
def test_unrounded_margins_and_confirmation(miss):
    rows = {str(t): miss for t in J.TIMES}
    rows["0"] = row()  # The fork cannot qualify.
    assert J.decision(rows) == (None, False)
    rows["48000"] = row()
    with pytest.raises(ValueError, match="continuation"):
        J.decision(rows)
    rows["3000"] = row()
    assert J.decision(rows) == (3000, False)
    rows["24000"] = row()
    assert J.decision(rows) == (3000, True)
    rows["48000"] = miss
    assert J.decision(rows) == (3000, False)
    del rows["48000"]
    with pytest.raises(ValueError, match="continuation"):
        J.decision(rows)


def test_exact_joint_denominator():
    result = J.percentages(row())
    assert result["joint"] == 801000/13349
    assert result["D"] == 1146900/14336
    assert result["Discs"] == 92200/2048
    item = row()
    item["pairs"]["disagree"]["total"] = 14336
    with pytest.raises(ValueError, match="denominator"):
        J.percentages(item)
