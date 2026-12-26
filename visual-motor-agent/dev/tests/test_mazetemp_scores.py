"""Task 00464. Local sampling, recovery windows and matched selection checks."""
import numpy as np
import pytest

import mazecursor as maze
import mazetemp_scores as scores


ROUTE = [3]*4+[1]*4
START = (1, 29, (1 << 35) | (1 << 30) | 1)


def games():
    # Includes a timeout at the goal, contact only on the last decision,
    # and a successful click after a block without any further movement.
    commands = [
        ROUTE+[4], [2, 2, 4]+ROUTE+[4], [2]*32, [4]*31+[2],
        ROUTE+[3]*24, ROUTE+[3, 4], [2, 0]+ROUTE+[4],
    ]
    n = len(commands)
    starts = np.tile(np.array(START, np.int64), (n, 1))
    lengths = np.full(n, 8, np.int16)
    a = np.full((n, 32), -1, np.int8)
    after = np.full_like(a, -1)
    totals = np.zeros((n, 32, 5), np.uint16)
    hit = np.zeros(n, np.int16)
    for i, path in enumerate(commands):
        c, goal, walls = START
        for j, action in enumerate(path):
            c = maze.move(c, action, walls)
            a[i, j], after[i, j] = action, c
            totals[i, j, action] = 1000
            if c == goal and action == 4:
                hit[i] = j+1
    rows = dict(actions=a, after=after, totals=totals, hit=hit)
    return starts, lengths, scores.distances(starts, lengths), rows


def test_contact_repeats_terminal_padding_and_eligibility():
    marks = scores.trials(*games())
    expected = dict(
        clicks=[1, 1, 0, 0, 0, 1, 1], reached=[1, 1, 0, 0, 1, 1, 1],
        decisions=[9, 12, 32, 32, 32, 10, 11], shortest=[1, 0, 0, 0, 0, 0, 0],
        eight=[1, 0, 0, 0, 1, 1, 0], excess=[0, 3, 0, 0, 0, 1, 2],
        misses=[0, 1, 0, 31, 0, 0, 0], blocked=[0, 2, 32, 1, 24, 1, 2],
        contacts=[0, 2, 31, 0, 23, 1, 2], repeats=[0, 1, 31, 0, 23, 0, 0],
        stalls=[0, 3, 32, 32, 24, 1, 2], stalled=[0, 1, 1, 1, 1, 1, 1],
        first_contact=[0, 1, 1, 0, 1, 1, 1], repeated_immediately=[0, 1, 1, 0, 1, 0, 0],
        moved_later=[0, 1, 0, 0, 0, 0, 1], clicked_later=[0, 1, 0, 0, 0, 1, 1],
        changed=[0]*7, changed_games=[0]*7)
    assert {k: v.tolist() for k, v in marks.items()} == expected


def test_changed_is_relative_to_local_first_maximum_including_successful_click():
    starts, lengths, table, rows = games()
    # A tie with the earlier U counts as a departure, a tie with the later R does not.
    rows["totals"][1, 0, 0] = 1000
    rows["totals"][1, 1, 3] = 1000
    rows["totals"][1, 11, 2] = 2000
    marks = scores.trials(starts, lengths, table, rows)
    assert marks["changed"].tolist() == [0, 2, 0, 0, 0, 0, 0]
    assert marks["changed_games"].sum() == 1
    summary = scores.summarize(marks, marks["clicks"], dict(all=np.ones(7, bool)))["all"]
    assert summary["games"] == 7 and summary["clicks"] == 4 and summary["changed"] == 2
    assert summary["paired"] == dict(both=4, rescued=0, lost=0, neither=3,
                                      delta_pp=0., low_pp=0., high_pp=0.)


def test_reject_mismatched_states_or_invalid_padding():
    starts, lengths, d, rows = games()
    with pytest.raises(ValueError, match="lengths"):
        scores.distances(starts, lengths+1)
    rows["after"][0, 0] = 1
    with pytest.raises(ValueError, match="simulator"):
        scores.trials(starts, lengths, d, rows)
    rows["after"][0, 0] = 2
    rows["totals"][0, 9, 0] = 2
    with pytest.raises(ValueError, match="padding"):
        scores.trials(starts, lengths, d, rows)
    rows["totals"][0, 9, 0] = 0
    rows["actions"][0, 8] = 3  # Edge block at the goal, instead of clicking.
    with pytest.raises(ValueError, match="terminal"):
        scores.trials(starts, lengths, d, rows)


def test_paired_interval_uses_covariance_and_sample_variance():
    old = np.array([True, True, False, False, False, False])
    now = np.array([True, False, True, True, False, True])
    diff = np.array([0., -100., 100., 100., 0., 100.])
    margin = 1.959963984540054*diff.std(ddof=1)/np.sqrt(len(diff))
    row = scores.paired(old, now)
    assert row == dict(both=1, rescued=3, lost=1, neither=1, delta_pp=33.333333,
                       low_pp=round(diff.mean()-margin, 6), high_pp=round(diff.mean()+margin, 6))
    reverse = scores.paired(now, old)
    assert reverse["low_pp"] == -row["high_pp"] and reverse["high_pp"] == -row["low_pp"]
    with pytest.raises(ValueError, match="paired"):
        scores.paired(old[:1], now[:1])


def test_shortest_bands_and_blind_selection_without_greedy():
    lengths = np.array([8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20])
    confirm = np.tile([False, False, True, True], 3)
    groups = scores.groups(lengths, confirm)
    assert {k: int(v.sum()) for k, v in groups.items()} == {
        "all": 12, "8-11": 4, "12-15": 4, "16-20": 4, "selection": 6, "confirm": 6}
    assert np.array_equal(groups["selection"], ~confirm)
    with pytest.raises(ValueError, match="confirmation half"):
        scores.groups(lengths, ~confirm)
    temperatures = dict(Greedy=0., High=.075, Mild=.01)
    arms = {k: dict(selection=dict(clicks=5), confirm=dict(clicks=6)) for k in temperatures}
    arms["Greedy"]["selection"]["clicks"] = 6
    arms["Mild"]["confirm"]["clicks"] = 0
    assert scores.select(arms, temperatures) == "Mild"
    arms["High"]["selection"]["clicks"] = 6
    assert scores.select(arms, temperatures) == "High"
