"""Task 00486. Check the extra target, real action and false dream separately."""
import numpy as np
import pytest

import dreamlesson_media as media
import mazecursor as maze


def test_earliest_arrival_needs_readability_even_after_the_goal():
    start = (0, 2, 0)
    path = np.array([[1, 2, 0], [2, 2, 0], [1, 2, 0], [1, 2, 0]])
    assert media.decision(start, path) == (2, "Arrival")
    path[3, 0] = -1
    assert media.decision(start, path) == (0, "Unreadable")
    path[3, 0] = 3
    path[1, 2] = 8
    assert media.decision(start, path) == (0, "Changed layout")
    path[1] = start
    assert media.decision(start, path) == (0, "Stall or revisit")


def fixture():
    start = (0, 2, 0)
    lamp = maze.strip.lights(1, 48601)[0, 0]
    moves = np.array([[0, 3, 3, 2], [1, 0, 3, 3], [2, 3, 3, 3], [3, 3, 2, 1]], dtype=np.int8)
    after = media.trace(np.array([start]*4), moves)[0]
    images = np.array([[maze.frame(state, a, lamp) for state, a in zip(states, route)]
                       for states, route in zip(after, moves)])
    images[0, 0] = maze.frame((2, 2, 0), 0, lamp)
    dreams = dict(ticks=np.array([1]), results=images[None], actions=moves[None],
                  arrival=np.array([1]), chosen=np.array([0]))
    policy = maze.frame(start, 3, lamp)[None]
    life = dict(game=[0], step=[0], before=np.array([start]), actual=after[3, :1],
                actions=np.array([3]), lights=lamp[None, None], policy=policy)
    lessons = dict(ticks=np.array([1]), forecast=policy, loss=np.array([0.01]))
    return life, dreams, lessons


def test_false_claim_and_real_action_preserved_without_simulator_correction():
    life, dreams, lessons = fixture()
    row, bank = media.sample(life, dreams, lessons, 0)
    assert row["chosen"] == 0 and row["move"] == 3 and row["dest"] == 1
    tr = row["branches"][0]
    assert tr["claim"] == 1 and not tr["true"] and tr["wrong"][0] != 0
    assert row["branches"][3]["claim"] == 2 and row["branches"][3]["true"]
    np.testing.assert_array_equal(bank.frames[tr["result"][0]], dreams["results"][0, 0, 0])
    np.testing.assert_array_equal(bank.frames[row["target"]][:16], dreams["results"][0, 0, 0, :16])
    assert not bank.frames[row["target"]][16:].any()
    assert not np.array_equal(bank.frames[row["policy"]][:16], bank.frames[row["target"]][:16])


def test_reject_wrong_selection_and_preserve_tie_order():
    life, dreams, lessons = fixture()
    dreams["results"][0, 3, 0] = maze.frame((2, 2, 0), 3, life["lights"][0, 0])
    row, _ = media.sample(life, dreams, lessons, 0)
    assert row["branches"][3]["claim"] == 1
    dreams["chosen"][0] = 3
    with pytest.raises(ValueError, match="chosen path"):
        media.sample(life, dreams, lessons, 0)
