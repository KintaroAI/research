"""Independent checks at the joint-start cutoff, resume boundary and final period."""
import json

import numpy as np
import pytest

import joint_long_check as J


@pytest.mark.parametrize("seed", [1, 2])
def test_known_replays_original_world_and_resumes_immediately(seed, monkeypatch):
    monkeypatch.setattr(J, "END", 72000)
    starts = J.C.replay(seed, J.END)
    labels = (((starts + 31) // 2000 + seed - 1) % 2).astype(np.int8)
    error = np.zeros((*labels.shape, 2), np.int64)
    world, pure = J.assignments("Known", seed, starts, labels, error)
    rows = slice(J.PREFIX, None)
    assert starts[J.PREFIX, 0] == 60001 - 32
    assert not pure[J.PREFIX:J.PREFIX+31, 0].any() and pure[J.PREFIX+31, 0]
    summary = J.extension(labels[rows], world[rows], pure[rows], np.ones_like(pure[rows]))
    assert summary["newest"] == dict(n=12000, a=6000, mixed=186, pure_wrong=0, mixed_wrong=0, ties=12000)
    assert summary["replay"]["ties"] == 84000
    assert summary["last_n"] == 96000 and summary["specialized"] and not summary["monopoly"]
    first = summary["visits"][0]
    assert first["step"] == 62000 and first["world"] == seed-1 and first["pure_n"] == 1969
    assert sum(v["newest_a"] + v["replay_a"] for v in summary["visits"]) == summary["last_a"]
    replay = np.flatnonzero(labels[J.PREFIX] != labels[J.PREFIX, 0])[0]
    labels[J.PREFIX, replay] = labels[J.PREFIX, 0]
    with pytest.raises(AssertionError, match="Training assignment"):
        J.assignments("Known", seed, starts, labels, error)
    starts[J.PREFIX, 0] += 1
    with pytest.raises(AssertionError, match="Replay sequence"):
        J.assignments("Known", seed, starts, labels, error)


def test_fixed_roles_ignore_earlier_success_and_no_second_joint_start(monkeypatch):
    monkeypatch.setattr(J, "END", 84000)
    starts = J.C.replay(1, J.END)
    labels = (((starts + 31) // 2000) % 2).astype(np.int8)
    choice = labels.copy()
    choice[-12000:] = 1 - labels[-12000:]
    error = np.stack((choice, np.zeros_like(choice)), axis=2).astype(np.int64)
    choice[:500] = 2
    world, pure = J.assignments("C", 1, starts, choice, error)
    rows = slice(J.PREFIX, None)
    summary = J.extension(choice[rows], world[rows], pure[rows], error[rows, :, 0] == 0)
    assert [r["step"] for r in summary["intervals"]] == [72000, 84000]
    assert [r["specialized"] for r in summary["intervals"]] == [True, False]
    assert not summary["specialized"] and not summary["monopoly"]
    assert summary["newest"]["pure_wrong"] == 6*1969
    assert summary["newest"]["mixed_wrong"] == 6*31
    assert summary["last_pure"] == summary["intervals"][-1]["pure"]
    assert summary["new_updates"] == np.sum([v["updates"] for v in summary["visits"]], axis=0).tolist()
    for i in (499, 500, J.PREFIX):
        before = choice[i, 5]
        choice[i, 5] = 2 if before != 2 else 0
        with pytest.raises(AssertionError, match="Training assignment"):
            J.assignments("C", 1, starts, choice, error)
        choice[i, 5] = before


def test_inclusive_floor_and_mixed_rows_in_monopoly():
    world = np.repeat(np.arange(2), 100)[:, None].repeat(8, axis=1)
    pure = np.ones_like(world, bool)
    choice = world.copy()
    choice[:5, 0] = 1
    assert J.period(choice, world, pure, ~pure)["specialized"]
    choice[5, 0] = 1
    assert not J.period(choice, world, pure, ~pure)["specialized"]
    choice.fill(0)
    pure[:3] = False
    choice[:2] = 1
    assert J.period(choice, world, pure, ~pure)["monopoly"]
    choice[2, 0] = 1
    assert not J.period(choice, world, pure, ~pure)["monopoly"]


def test_corrupted_boundaries_and_restored_forecast(tmp_path):
    prefix = tmp_path / "old"
    prefix.mkdir()
    rows = [dict(step=i, elapsed=i, halves=[], updates=0, forecasts=["A", "B"])
            for i in range(0, J.END+1, J.VISIT)]
    rendered = [json.dumps(row) + "\n" for row in rows]
    (prefix / "boundaries.jsonl").write_text("".join(rendered[:31]))
    path = tmp_path / "boundaries.jsonl"
    path.write_text("".join(rendered))
    (tmp_path / "restored.json").write_text(json.dumps(dict(rows[30], forecasts=["B", "A"])))
    with pytest.raises(ValueError, match="State after restoration"):
        J.restored(tmp_path, prefix, None, None)
    path.write_text("".join(rendered[:31] + rendered[30:]))
    with pytest.raises(ValueError, match="Unexpected visit boundaries"):
        J.restored(tmp_path, prefix, None, None)
    path.write_text("".join(rendered[1:]))
    with pytest.raises(ValueError, match="Changed boundary prefix"):
        J.restored(tmp_path, prefix, None, None)
