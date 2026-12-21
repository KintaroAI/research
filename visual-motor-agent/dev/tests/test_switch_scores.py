"""Synthetic checks of direction-sensitive forecasts on matched rotating boards."""
import json

import numpy as np
import pytest

import switch_scores as C
from shift_data import render


def test_joint_denominators_and_common_answers():
    right = np.tile(np.arange(16), (3, 1))
    left = np.roll(right, 2, axis=1)
    a, b = right.copy(), left.copy()
    a[1] = left[1]
    b[2] = right[2]
    clear = np.ones_like(a, bool)
    row = C.counts((a, clear), (b, clear), right, left)
    assert row == dict(total=48, right=32, left=32, both=16, both_clear=16,
                       right_only=16, left_only=16, neither=0, common_right=16, common_left=16,
                       frame_total=3, both_frames=1, both_clear_frames=1)
    clear[0, 5] = False
    a[0, 8] = b[0, 8] = 65
    row = C.counts((a, clear), (b, clear), right, left)
    assert row["both"] == 15 and row["both_clear"] == 14 and row["neither"] == 1
    assert row["both_frames"] == row["both_clear_frames"] == 0
    assert row["right_only"]+row["left_only"]+row["neither"]+row["both"] == row["total"]


def test_inclusive_acquisition_threshold_and_clear_hits():
    def row(n, clear=0):
        return dict(correct=n, clear_correct=clear, total=1600)

    # 100 uniform hits, plus 160 exact and 32 clear hits above the respective floors.
    assert C.acquired(row(260, 35), row(25, 3), row(0))
    assert not C.acquired(row(259, 35), row(25, 3), row(0))
    assert not C.acquired(row(260, 34), row(25, 3), row(0))
    assert not C.acquired(row(260, 35), row(101, 3), row(0))
    assert not C.acquired(row(260, 35), row(25, 3), row(101))
    with pytest.raises(ValueError, match="counts"):
        C.acquired(dict(row(260), total=1616), row(0), row(0))


def test_both_final_saves_are_required():
    def row(right, left, both, acquired=True):
        result = dict(total=1600, right=right, left=left, both=both)
        result.update(C.criteria(result, dict(right=acquired, left=True)))
        return result

    strong = row(1200, 1120, 960)
    assert strong["reliable"] and strong["strong"]
    assert not row(1200, 1120, 959)["strong"]
    assert not row(1119, 1200, 960)["strong"]
    assert not row(800, 800, 400, False)["reliable"]
    rows = {"0": row(0, 0, 0, False), "3500": row(800, 800, 400), "4000": strong}
    result = C.decision([0, 3500, 4000], rows)
    assert result == dict(last=[3500, 4000], reliable=True, strong=False, worst_pct=50.,
                          worst_tick=3500, worst_direction="right", worst_joint_pct=25.)
    rows["3500"] = row(1200, 1120, 960)
    assert C.decision([0, 3500, 4000], rows)["strong"]
    rows["4000"] = row(800, 600, 399)
    assert not C.decision([0, 3500, 4000], rows)["reliable"]


def fixture_exam(test):
    phase = np.arange(7)[:, None, None, None]
    t = np.arange(-23, 9)[None, None, :, None]
    last = np.arange(16)+np.arange(2)[None, :, None, None]
    delta = ((phase+t)//7)*(1 if test == "left" else -1)
    ids = ((last+delta) % 16).astype(np.uint8)
    return dict(history=ids[:, :, :24], future=ids[:, :, 24:])


def test_reject_unpaired_last_grid(monkeypatch):
    def different(test):
        data = fixture_exam(test)
        if test == "left":
            data = {k: np.roll(x, 1, axis=-1) for k, x in data.items()}
        return data

    monkeypatch.setattr(C.S, "STARTS", 2)
    monkeypatch.setattr(C.S, "exam", different)
    with pytest.raises(ValueError, match="different boards"):
        C.paired_targets()


def test_archive_integration_with_uneven_schedule_and_immutable_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(C.S, "STARTS", 2)
    monkeypatch.setattr(C.S, "exam", fixture_exam)
    folder = tmp_path / "Run"
    folder.mkdir()
    meta = dict(mode="Pixels", tests=["right", "left"], directions="RLL", saves=[0, 500, 1000, 1500])
    info = folder / "info.json"
    info.write_text(json.dumps(meta))
    for test in C.TESTS:
        exam = fixture_exam(test)
        target = render(exam["future"])
        copy = render(np.broadcast_to(exam["history"][:, :, -1:], exam["future"].shape))
        always_right = render(fixture_exam("right")["future"])
        for name, pixels in (("optical", target), ("forecast_0", copy), ("forecast_500", always_right),
                             ("forecast_1000", target), ("forecast_1500", target)):
            np.savez(folder / f"{test}_{name}.npz", pixels=pixels)
    original = C.S.tables(tmp_path)
    summary = tmp_path/"summary.json"
    timestamp = summary.stat().st_mtime_ns
    actual = C.tables(tmp_path)
    assert summary.stat().st_mtime_ns == timestamp and original == json.loads(summary.read_text())
    assert actual == json.loads((tmp_path/"pairs.json").read_text())
    assert actual["decision"]["strong"] and actual["decision"]["reliable"]
    assert actual["results"]["0"]["neither"] == 224
    assert actual["results"]["500"]["common_right"] == 224
    assert actual["results"]["1000"]["both_clear_frames"] == 14
    row = actual["results"]["1500"]
    assert row["both"] == row["both_clear"] == 224
    assert all(counts["both"] == 32 for counts in row["ages"].values())
    (tmp_path/"pairs.json").write_text("{}")
    with pytest.raises(ValueError, match="Different archived"):
        C.tables(tmp_path)
    assert (tmp_path/"pairs.json").read_text() == "{}"
    info.write_text(json.dumps(dict(meta, directions="RL")))
    with pytest.raises(ValueError, match="schedule"):
        C.tables(tmp_path)
