"""Task 00464. Independent navigation and temperature counterexamples."""
import random

import numpy as np
import pytest

import mazetemp
import mazetemp_verify as audit


def test_sampling_uses_bit_depth_temperature_and_shared_cdf_side():
    tied = np.full((5, 5), 1000, np.uint16)
    draws = np.array([0., .2, .4, .6, .8])
    assert audit.commands(tied, draws, 0).tolist() == [0]*5
    assert audit.commands(tied, draws, .05).tolist() == list(range(5))
    rng = np.random.default_rng(162)
    lamps = rng.integers(0, 64*255+1, (2048, 5), dtype=np.uint16)
    u = rng.random(len(lamps))
    for temp in audit.ARMS.values():
        expected = mazetemp.choose(lamps, np.full(len(u), temp), u)
        np.testing.assert_array_equal(audit.commands(lamps, u, temp), expected)
    lamps[0, 4] = 64*255+1
    with pytest.raises(ValueError, match="lamp"):
        audit.commands(lamps, u, .01)


def test_trials_are_disjoint_and_fixed_for_confirmation():
    data = mazetemp.layouts(random.Random(8), set(), 6)
    d, n = audit.histories(data, set())
    assert d.shape == (6, 36) and n > 6
    with pytest.raises(ValueError, match="Overlap"):
        audit.histories(data, {data["past"][0, 0, 2]})
    data["lengths"][0] += 1
    with pytest.raises(ValueError, match="shortest"):
        audit.histories(data, set())
    data["commands"][:, -1] = 0
    with pytest.raises(ValueError, match="final click"):
        audit.histories(data, set())


def test_first_disagreement_uses_shared_scores_then_branches_once():
    a = np.array([[0, 0, 1, -1], [0, 2, 2, 1]])
    sums = np.ones((*a.shape, 5), np.uint16)
    rows = dict(actions=a.copy(), totals=sums.copy())
    rows["actions"][0, 1] = 2
    rows["totals"][0, 2] += 1
    assert audit.prefixes(rows, []) == 7
    assert audit.prefixes(rows, [(a, sums)]) == 1
    rows["totals"][0, 1] += 1
    with pytest.raises(ValueError, match="identical prefixes"):
        audit.prefixes(rows, [(a, sums)])


def fixtures():
    starts = np.tile([0, 35, 0], (2, 1))
    actions = np.array([[0, 0]+[3]*5+[1]*5+[4]+[-1]*19, [3, 2]*15+[3, 0]], np.int8)
    after = np.array([[0, 0, 1, 2, 3, 4, 5, 11, 17, 23, 29, 35, 35]+[-1]*19,
                      [1, 0]*15+[1, 1]], np.int8)
    totals = np.where(actions[..., None] == np.arange(5), 8300, 0).astype(np.uint16)
    data = dict(starts=starts, lengths=np.full(2, 10, np.int16), uniform=np.full(actions.shape, .5))
    rows = dict(actions=actions, after=after, totals=totals, hit=np.array([13, 0], np.int16))
    return data, audit.maze.distances(starts), rows


def test_contact_requires_time_to_react_and_padding_is_never_scored():
    inputs, distances, rows = fixtures()
    scores = audit.replay(inputs, distances, rows, 0)
    assert scores["decisions"].tolist() == [13, 32]
    assert scores["blocked"].tolist() == [2, 1]
    assert scores["contacts"].tolist() == [2, 0]
    assert scores["repeats"].tolist() == [1, 0]
    assert scores["moved_later"].tolist() == scores["clicked_later"].tolist() == [True, False]
    assert scores["repeated_immediately"].tolist() == [True, False]
    assert scores["excess"].tolist() == [2, 0]
    rows["totals"][0, 13, 0] = 99
    with pytest.raises(ValueError, match="after click"):
        audit.replay(inputs, distances, rows, 0)


def test_sampling_uses_own_observation_and_detects_wrong_draw_or_cursor():
    inputs, distances, rows = fixtures()
    # One sampled right turn when the five intensities are tied.
    inputs["uniform"][1, 0] = .7
    rows["totals"][1, 0] = 7000
    assert audit.replay(inputs, distances, rows, .01)["changed"].tolist() == [0, 1]
    inputs["uniform"][1, 0] = .5
    with pytest.raises(ValueError, match="sampled commands"):
        audit.replay(inputs, distances, rows, .01)
    inputs["uniform"][1, 0] = .7
    rows["after"][1, 0] = 0
    with pytest.raises(ValueError, match="cursor trace"):
        audit.replay(inputs, distances, rows, .01)


def test_sliding_cpu_history_contains_only_prior_executed_moves_and_their_lamps():
    data, _, rows = fixtures()
    data["past"] = np.repeat(data["starts"][:, None], 24, axis=1)
    data["commands"] = np.full((2, 24), 4, np.int8)
    data["lights"] = audit.check.lights(112, 44).reshape(2, 56, 8, 8)
    for tick in (0, 1, 23, 24, 31):
        history = audit.hand(data, rows, 1, tick)
        commands = np.r_[data["commands"][1], rows["actions"][1, :tick]][-24:]
        assert audit.check.read(history).argmax(-1).tolist() == commands.tolist()
        for j, a in enumerate(commands):
            x = 8+int(a)*10
            np.testing.assert_array_equal(history[j, 4:12, x:x+8], data["lights"][1, j+tick])
    with pytest.raises(ValueError, match="Inactive"):
        audit.hand(data, rows, 0, 13)


def test_pairing_and_selection_cannot_use_confirmation_wins():
    old = np.array([1, 0, 1, 0, 0], bool)
    new = np.array([1, 1, 0, 0, 1], bool)
    pairs = audit.differences(old, new)
    assert pairs["both"] == pairs["lost"] == pairs["neither"] == 1
    assert pairs["rescued"] == 2 and pairs["delta_pp"] == 20
    assert pairs["low_pp"] == round(20-1.959963984540054*np.sqrt(1400), 6)
    arms = {k: dict(selection=dict(clicks=5), confirm=dict(clicks=10)) for k in audit.ARMS}
    arms["Greedy"]["selection"]["clicks"] = 10
    arms["T010"]["confirm"]["clicks"] = 0
    assert audit.select(arms) == "T010"


def test_lamp_sum_rounding_tolerance_does_not_allow_an_action_change():
    draws = np.full(20, .1)
    stored = np.full((20, 5), 4000, np.uint16)
    generated = stored.copy()
    generated[0, 0] += 25
    assert audit.compare_forecasts(generated, stored, draws, .05) == 25
    generated[0, 0] += 40
    with pytest.raises(ValueError, match="brightness"):
        audit.compare_forecasts(generated, stored, draws, .05)
    generated[0, 0] = 3999
    with pytest.raises(ValueError, match="greedy choice"):
        audit.compare_forecasts(generated, stored, draws, .05)
    generated[0, 0] = 4001
    draws[0] = .2
    with pytest.raises(ValueError, match="sampled choice"):
        audit.compare_forecasts(generated, stored, draws, .05)
