"""CPU checks of post-switch cursor accounting and frozen-trial diagnostics."""
import hashlib
import json

import numpy as np
import pytest

import command_eval as ev
from command_schedule import SCHEDULE
from world.printed_glyphs import ALPHABET, glyphs


def rows(number, arm, initial=0):
    return {str(t): dict(held=dict(n=180, hit=initial), seen=dict(n=180, hit=180))
            for t in SCHEDULE[number][arm]}


def test_first_strict_fall_in_updates():
    arm = "Fresh"
    trial = rows(408, arm, 180)
    assert ev.decisions(408, arm, trial)["first_below_80_at"] is None
    trial["100001"]["held"]["hit"] = 144
    trial["100004"]["held"]["hit"] = 143
    trial["100500"]["held"]["hit"] = 5
    assert ev.decisions(408, arm, trial)["first_below_80_at"] == 4


@pytest.mark.parametrize("arm,offset", [("Initial", 0), ("Return", 300000)])
def test_first_pass_relative_to_practice(arm, offset):
    trial = rows(409, arm)
    assert ev.decisions(409, arm, trial) == dict(eighty_at=None, within_five_at=None)
    trial[str(offset+32)]["held"]["hit"] = 143
    trial[str(offset+500)]["held"]["hit"] = 144
    trial[str(offset+6000)]["held"]["hit"] = 170
    trial[str(offset+12000)]["held"]["hit"] = 171
    assert ev.decisions(409, arm, trial) == dict(eighty_at=500, within_five_at=12000)


def test_retention_gate_recovery_and_inclusive_thresholds():
    arm = "Thirty"
    trial = rows(410, arm)
    trial["0"]["held"]["hit"] = 109
    trial["100000"]["held"]["hit"] = 162
    trial["300000"]["held"]["hit"] = 144
    trial["312000"]["held"]["hit"] = 153
    result = ev.decisions(410, arm, trial)
    assert not result["acquired"] and result["retained"] is result["within_five_at"] is None
    trial["0"]["held"]["hit"] = 108
    result = ev.decisions(410, arm, trial)
    assert result == dict(acquired=True, retained=True, loss_points=10, within_five_at=12000,
                          familiar_gap=10)
    trial["300000"]["held"]["hit"] = 143
    assert not ev.decisions(410, arm, trial)["retained"]
    trial["300000"]["held"]["hit"] = 153
    assert ev.decisions(410, arm, trial)["within_five_at"] == 0
    trial["100000"]["held"]["hit"] = 172
    result = ev.decisions(410, arm, trial)
    assert result["retained"] is False and result["within_five_at"] is None


def test_individual_tiles_do_not_grant_a_vote():
    r = ev.world.TILES["R"]
    other = glyphs(16)[ALPHABET.index("A")]
    tiles = np.stack([r, r, other, np.full_like(r, 22)])
    assert ev.tiles(tiles) == dict(clear_tiles=2, blank_tiles=1)
    assert ev.check.decode(tiles[None])[0] == b"?"
    # Still nearest to R but too far from the template to use as a clear command.
    noisy = np.clip(r.astype(int)+60, 0, 255).astype(np.uint8)
    assert ev.tiles(noisy[None]) == dict(clear_tiles=0, blank_tiles=0)


def test_follow_deadline(tmp_path, monkeypatch):
    times = iter((50, 3549, 3550))
    sleeps = []
    monkeypatch.setattr(ev.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(ev.time, "sleep", sleeps.append)
    with pytest.raises(TimeoutError, match="state_500.json"):
        ev.wait(tmp_path, 500)
    assert sleeps == [1]


def test_recount_matches_pixels_and_detects_changed_paths(tmp_path):
    folder = tmp_path/"Return"
    (folder/"weights").mkdir(parents=True)
    (folder/"forecasts").mkdir()
    starts = ev.play.trials()
    data = ev.play.rollout(starts, lambda x: np.full((len(x), 8, 64, 64), 22, np.uint8))
    weights = np.zeros(2699200, np.float32)
    digest = hashlib.sha256(weights).hexdigest()
    np.save(folder/"weights"/"300500.npy", weights)
    state = dict(tick=300500, steps=300500, sha256=digest)
    (folder/"state_300500.json").write_text(json.dumps(state))
    row = dict(tick=300500, sha256=digest, **ev.play.scores(data))
    (folder/"test_300500.json").write_text(json.dumps(row))
    path = folder/"forecasts"/"300500.npz"
    np.savez_compressed(path, **data)
    images = ev.check.render()
    assert ev.recount(folder, 300500, starts, images) == row
    diag = ev.diagnostics(data, row["held"])
    assert diag["blank_tiles"] == 720 and diag["clear_tiles"] == diag["two_optimal"] == 0
    data["glyphs"][30, 0, :3] = ev.world.TILES["D"]
    np.savez_compressed(path, **data)
    with pytest.raises(ValueError, match="Different reconstructed actions"):
        ev.recount(folder, 300500, starts, images)
