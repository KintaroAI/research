"""Independent checks of the scripts, dreamed history and denominator conventions."""
import numpy as np
import pytest

import longdream
import longdream_scores
import longdream_verify as audit


def three_games():
    starts = np.array([[0, 1, 1 << 6]]*3, np.int64)
    lights = audit.check.lights(12, 454).reshape(3, 4, 8, 8)
    commands = np.array([[3, 4, -1, -1], [1, 0, 4, 1], [3, 2, 3, 2]], np.int8)
    cells = np.array([[1, 1, -1, -1], [0, 0, 0, 0], [1, 0, 1, 0]])
    images = np.zeros((3, 4, 64, 64), np.uint8)
    for j, a in enumerate(commands.T):
        ids = np.flatnonzero(a >= 0)
        state = starts[ids]
        state[:, 0] = cells[ids, j]
        images[ids, j] = audit.game.render(state, a[ids], lights[ids, j])
    images[0, 1] = 0  # terminal prediction is saved but has no known replacement maze
    images[1, 0, 16:] = 18  # first error, followed by three correct boards
    return starts, lights, commands, images


def test_minimum_schedule_costs_by_start_and_canonical_walk():
    data, report = longdream.scripts()
    starts = data["starts"]
    d, lengths = audit.game.lengths(starts)
    assert audit.scripts(data, d, lengths) == report
    assert report == dict(shifted_starts=31, early=43, late=2, on_time=2259)
    assert np.bincount(audit.minimum_shifts(starts)).tolist() == [257, 23, 5, 0, 3]
    data["shifted"][0] ^= True
    with pytest.raises(ValueError, match="schedule flags"):
        audit.scripts(data, d, lengths)
    data["walk"][0, 1] = 4
    with pytest.raises(ValueError, match="may not click"):
        audit.scripts(data, d, lengths)


def test_success_early_excludes_click_and_padding_with_stalls_counted_separately():
    starts, _, a, images = three_games()
    trace = audit.outcomes(starts, a, images)
    assert trace["hit"].tolist() == [2, 0, 0]
    assert trace["first_error"].tolist() == [0, 1, 0]
    assert trace["scored"][0].tolist() == [True, False, False, False]
    assert trace["exact"][1].tolist() == [False, True, True, True]
    summary = audit.summary(starts, np.ones(3), trace)
    assert summary["prefix"] == [2, 1, 1, 1]
    assert summary["horizon"]["4"] == dict(eligible=2, exact=2, prefix=1, finished=1, clean_finishes=1,
                                            all_moved=1, all_moved_prefix=1, half_moved=1, half_moved_prefix=1,
                                            no_moves=1, no_moves_prefix=0)
    counts = summary["totals"]
    assert counts["scored"] == 9 and counts["decisions"] == 10 and counts["stalls"] == 4
    assert counts["wall"] == 2 and counts["edge"] == counts["missed"] == 1
    assert counts["shortest"] == counts["clean_clicks"] == counts["first_wall"] == 1
    assert counts["complete_exact"] == 1 and counts["reached"] == 2
    assert summary == longdream_scores.summary(starts, dict(actions=a, **trace))


def test_invalid_postclick_command_or_prediction_rejected():
    starts, _, a, images = three_games()
    a[0, 2] = 0
    with pytest.raises(ValueError, match="Action after"):
        audit.outcomes(starts, a, images)
    a[0, 2] = -1
    images[0, 2, 0, 0] = 150
    with pytest.raises(ValueError, match="Predicted after"):
        audit.outcomes(starts, a, images)


@pytest.mark.parametrize("free", [False, True])
def test_history_preserves_low_contrast_board_and_restores_lights(free):
    starts, lamps, actions, images = three_games()
    if not free:
        actions[:] = np.array([3, 2, 3, 2])
    history = np.zeros((3, 24, 64, 64), np.uint8)
    draws = []
    for step, a in enumerate(actions.T):
        active = a >= 0
        if free:
            draws.append(audit.game.render(starts[active], a[active], lamps[active, step]))
        draws.append(images[active, step])
    data = dict(history=history, lights=lamps)
    rows = longdream.rollout(starts, history, lamps, lambda _: draws.pop(0), None if free else actions)
    sha = rows["history_sha256"].item()
    assert audit.history(data, rows, free) == sha
    rows["results"][1, 0, :16] = 140
    assert audit.history(data, rows, free) == sha
    rows["results"][1, 0, 31, 30] += 1
    assert audit.history(data, rows, free) != sha


def test_matched_gains_and_losses_separate_prefixes_from_steps():
    early = np.array([[1, 0], [0, 1], [1, 0], [0, 1]], bool)
    late = np.array([[0, 1], [1, 0], [1, 1], [0, 0]], bool)
    result = audit.paired(early, late)
    assert result["prefix"] == dict(both=[1, 0], gained=[1, 1], lost=[1, 0], neither=[1, 3])
    assert result["exact"]["gained"] == [1, 2] and result["exact"]["lost"] == [1, 2]
