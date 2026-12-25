"""Task 00448. Matched histories, command feedback and causal visits."""
import numpy as np
import pytest

import cursorblock_world as world
from cursorblock_eval import feedback
from cursorfork import LIMIT
from cursorfork_eval import initial, rollout
from cursorfork_inputs import catalog, grid_lights, history
import square_world as squares


def single():
    starts = np.array([[0, 2, 1]], np.int16)
    lights = squares.lights(LIMIT, 34)[None]
    return dict(starts=starts, lights=lights, past=np.zeros((1, 20, 64, 64), np.uint8))


def test_grid_lights_match_source_and_do_not_depend_on_block():
    triples = catalog()
    assert len(set(map(tuple, triples))) == 480
    expected = feedback()
    draw = grid_lights()
    for i, (c, g, b) in enumerate(world.trials()[72:216], 72):
        assert np.any((triples == (c, g, b)).all(1))
        np.testing.assert_array_equal(draw[0, c, g], expected[i])
    assert not np.array_equal(draw[0], draw[1])


def test_after_click_and_after_timeout():
    lights = squares.lights(3, 19)
    track = dict(before=[(0, 1, 8), (1, 1, 8), (1, 3, 2)],
                 after=[(1, 1, 8), (1, 3, 2)], reset=[True, False, False], actions=[b"R", b"C"])
    frames = history(track, lights, 2)
    assert np.array_equal(frames[:8], np.repeat(world.draw(0, 1, 8)[None], 8, 0))
    assert np.array_equal(frames[8:12], world.signal(0, 1, 8, "R", lights[0]))
    assert np.array_equal(frames[12:16], np.repeat(world.draw(1, 1, 8)[None], 4, 0))
    assert np.array_equal(frames[16:], world.signal(1, 1, 8, "C", lights[1]))
    track["reset"][-1] = True
    assert np.array_equal(history(track, lights, 2), np.repeat(world.draw(1, 3, 2)[None], 20, 0))


def test_only_older_pixels_differ_at_a_fork():
    data = single()
    carry, reset = initial(data, True), initial(data, False)
    np.testing.assert_array_equal(carry[:, -4:], reset[:, -4:])
    np.testing.assert_array_equal(carry[:, :20], data["past"])
    assert not np.array_equal(carry, reset)


def test_visit_rule_cannot_prevent_first_collision_and_feeds_back_the_executed_move():
    scores = np.array([[0., .5, 0., .7, 0.]])
    observed = []
    def predict(pixels):
        observed.append(pixels.copy())
        return scores
    inputs = single()
    plain = rollout(inputs, "reset_off", lambda x: scores)
    assisted = rollout(inputs, "reset_on", predict)
    assert plain["actions"][0].tolist() == [b"R"]*LIMIT
    assert assisted["actions"][0, :2].tolist() == [b"R", b"D"]
    assert not assisted["familiarity"][0, 0].any()
    assert assisted["familiarity"][0, 1, 3] == pytest.approx(1 + 2**(-.25))
    np.testing.assert_array_equal(assisted["boards"][0, :3, 0], [0, 0, 6])
    np.testing.assert_array_equal(observed[2][0, 16:20], world.signal(0, 2, 1, "D", inputs["lights"][0, 1]))


def test_click_ends_episode_and_padding_is_empty():
    commands = iter("DRRUC")
    data = rollout(single(), "carry_off",
                   lambda x: np.eye(5)[[squares.COMMANDS.index(next(commands))]])
    assert data["hit"][0] == 5
    assert (data["actions"][0, 5:] == b"").all()
    assert (data["boards"][0, 6:] == -1).all()
    assert not data["brightness"][0, 5:].any()
