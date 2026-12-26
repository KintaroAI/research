"""Mutation tests for the independent evaluation of paired forecasts."""
from hashlib import sha256

import numpy as np
import pytest

import paired_verify as audit


def fixture():
    """One ten-step detour with a hit and a second game that always clicks too early."""
    mask = sum(1 << i for i in (2, 8, 14, 33, 34, 35))
    start = np.array([[0, 4, mask]]*2, np.int64)
    d, lengths = audit.maze.lengths(start)
    a = [3, 1, 1, 1, 3, 3, 3, 0, 0, 0, 4]
    cells = [0, 1, 7, 13, 19, 20, 21, 22, 16, 10, 4, 4]
    order = np.array([a+[0]*21, [4]*32], np.int8)
    teacher = np.broadcast_to(order[0, :8], (2, 8))
    lights = audit.check.lights(64, 22).reshape(2, 32, 8, 8)
    opening = audit.maze.render(start, np.array([4, 4]), lights[:, -1])
    history = np.repeat(opening[:, None], 24, axis=1)
    data = dict(starts=start, history=history, lights=lights, teacher=teacher)
    live = np.zeros((2, 32, 64, 64), np.uint8)
    proposal = np.zeros_like(live)
    after = np.full((2, 32, 3), -1, np.int64)
    sha = sha256()
    previous = start.copy()
    for k, cmd in enumerate(order.T):
        ids = [0, 1] if k < len(a) else [1]
        following = previous.copy()
        following[0, 0] = cells[min(k+1, len(a))]
        after[ids, k] = following[ids]
        for pixels, state in ((proposal, previous), (live, following)):
            sha.update(history[ids])
            pixels[ids, k] = audit.maze.render(state, cmd, lights[:, k])[ids]
            history = np.concatenate((history[:, 1:], pixels[:, k:k+1]), axis=1)
        previous = following
    live[0, 10] = 0  # No attempt to reproduce the new layout on a successful click.
    order[0, 11:] = -1
    inserted = np.zeros((2, 5, 8, 64, 64), np.uint8)
    for k, cell in enumerate((0, 6, 0, 1, 0)):
        outcome = start.copy()
        outcome[:, 0] = cell
        inserted[:, k, 0] = audit.maze.render(outcome, np.full(2, k), lights[:, 0])
    policy = np.stack((proposal[:, :4], live[:, :4]), axis=2).reshape(2, 8, 64, 64)
    teacher_path = np.repeat(live[:1, :4], 2, axis=0)
    teacher_path[:, 0] = inserted[:, 3, 0]
    rows = dict(actions=order, hit=np.array([11, 0], np.int16), live_policy=proposal, live=live,
                history_sha256=np.array(sha.hexdigest()), after=after, policy=policy, inserted=inserted,
                dream=teacher_path, free_policy=proposal[:, :4].copy(), free=live[:, :4].copy())
    return data, d, lengths, rows


def test_scored_frames_omit_terminal_and_padding_and_retain_failed_clicks():
    result = audit.scores(*fixture(), tick=0)
    assert result["play"] == dict(clicks=1, reached=1, shortest=1, excess=0, eight=1, decisions=43,
                                  blocked=0, misses=32, stalls=32, stalled=1, optimal=11, scored=42,
                                  exact=42, changed=10, changed_exact=10, blocked_exact=0,
                                  command=42, joint=42)
    assert result["policy"] == dict(teacher=1, optimal=1, changed=1, blocked=0, misses=1, exact=2, joint=1)
    assert result["all_five"] == result["command_five"] == result["joint_five"] == 2
    assert result["inserted"]["all"]["copy"] == 6
    assert result["inserted"]["all"]["fixed"] == 4
    assert result["inserted"]["changed"]["count"] == 4
    assert result["inserted"]["blocked"]["count"] == 4
    assert result["inserted"]["misses"]["count"] == 2
    assert result["inserted"]["other"]["count"] == 8
    assert result["dream"]["optimal_prefix"] == [2]*4
    assert result["free"]["optimal_prefix"] == [1]*4


def test_credit_for_light_is_distinct_from_board_and_joint():
    data, d, _, rows = fixture()
    rows["inserted"][1, 1, 0, :16] = rows["inserted"][1, 3, 0, :16]
    rows["inserted"][0, 0, 0, 16:] = 0
    result = audit.openings(data, rows, d)
    assert (result["command_five"], result["all_five"], result["joint_five"]) == (1, 1, 0)
    group = result["inserted"]["all"]
    assert (group["command"], group["exact"], group["joint"]) == (9, 9, 8)
    assert result["inserted"]["own"]["joint"] == 2


def test_prefix_stays_failed_after_a_later_correct_board():
    data, d, lengths, rows = fixture()
    rows["free"][1, 1, 16:] = 0
    result = audit.scores(data, d, lengths, rows, tick=0)
    assert result["free"]["exact"] == [2, 1, 2, 2]
    assert result["free"]["exact_prefix"] == [2, 1, 1, 1]
    assert result["prior"]["exact_prefix"] == [2, 2, 2, 2]


def test_imagination_reuses_raw_predicted_board_and_restores_command():
    data, _, _, rows = fixture()
    rows["free"][0, 0, 18, 37] = 111
    rows["free"][0, 0, :16] = 0
    draws = []
    audit.imagination(data, rows, np.array([0]), lambda x, y: draws.append(x.copy()))
    # Six opening forecasts, then three supplied forecasts precede the second free proposal.
    assert len(draws) == 15
    np.testing.assert_array_equal(draws[4][:, :-1], draws[0][:, 1:])
    assert draws[9][0, -1, 18, 37] == draws[10][0, -1, 18, 37] == 111
    np.testing.assert_array_equal(draws[9][0, -1, :16], draws[4][0, -1, :16])


@pytest.mark.parametrize(("key", "message"), [
    ("actions", "live commands"), ("after", "simulator"), ("live", "Forecast after"),
    ("hit", "completion times"), ("history_sha256", "live inputs"),
])
def test_corrupt_terminal_trace_or_input_hash_rejected(key, message):
    data, d, lengths, rows = fixture()
    if key == "history_sha256":
        rows[key] = np.array("unrelated")
    elif key == "hit":
        rows[key][0] += 1
    else:
        rows[key][0, 11] += 1
    with pytest.raises(ValueError, match=message):
        audit.live(data, rows, d, lengths)
