"""Task 00449. Keep the state at the fork and use the action actually sent."""
import numpy as np
import pytest

import cursorblock_world as W
import cursorsoft_pilot as pilot
import cursorsoft_train as T
from square_world import lights


def recording(n):
    game = W.Game()
    past = dict(actions=np.full(n, b"C"), before=np.empty((n, 3), np.uint8),
                after=np.empty((n, 3), np.uint8), reset=np.empty(n, bool))
    for i in range(n):
        past["reset"][i] = game.reset
        if game.reset:
            game.start()
        past["before"][i] = game.current
        past["after"][i] = game.act("C")
    return past, game


@pytest.mark.parametrize("n", [12, 17])
def test_resuming_preserves_game_generator_history_and_visits(n):
    past, expected = recording(n)
    light = lights(n+1, W.LIGHT_SEED)
    game, window, memory = T.recover(past, light)
    assert game.current == expected.current and game.used == expected.used
    memory, key, levels = T.begin(game, window, memory, n+1)
    if expected.reset:
        expected.start()
        assert not levels.any()
        assert np.all(window[:24] == W.draw(*expected.current))
    else:
        assert levels[-1] == pytest.approx(sum(2.**(-i/4) for i in range(6)))
        np.testing.assert_array_equal(window[16:20], W.signal(*expected.current, "C", light[n-1]))
    assert game.current == expected.current
    T.finish(game, window, memory, key, "L", light[n])
    np.testing.assert_array_equal(window[24:28], W.signal(*expected.current, "L", light[n]))
    assert np.all(window[28:] == W.draw(*expected.act("L")))
    assert game.rng.bit_generator.state == expected.rng.bit_generator.state


@pytest.mark.parametrize("field", ["before", "after", "reset"])
def test_reject_inconsistent_prefix(field):
    past, _ = recording(15)
    past[field][0] = 0
    with pytest.raises(ValueError, match="mismatch"):
        T.recover(past, lights(15, W.LIGHT_SEED))


def test_penalty_precedes_sampling_and_tape_is_ignored_by_greedy():
    pixels = np.zeros((4, 5, 8, 8), np.float32)
    pixels[:, 0] = .8
    pixels[:, 1] = .63
    visits = np.array([1., 0., 0., 0., 0.])
    assert T.decide(pixels, visits, 0., .05) == ("U", "D", "D")
    assert T.decide(pixels, visits, T.TEMP, .05) == ("U", "D", "U")
    assert T.decide(pixels, visits, T.TEMP, .5) == ("U", "D", "D")


def test_pilot_feeds_back_sampled_command_and_stops_on_click():
    start = (1, 7, 2)
    tape = np.full((1, pilot.LIMIT), .5)
    tape[0, 0] = .9
    inputs = dict(starts=np.array([start]), past=np.zeros((1, 20, 64, 64), np.uint8),
                  lights=lights(pilot.LIMIT, W.LIGHT_SEED)[None])
    seen = []

    def predict(batch):
        seen.append(batch.copy())
        return np.array([[.8, .79, 0., 0., 0.]]) if len(seen) == 1 else np.array([[0., 0., 0., 0., 1.]])

    played = pilot.sampled(inputs, True, predict, tape)
    assert len(seen) == 2 and played["hit"][0] == 2
    assert played["actions"][0, :2].tolist() == [b"D", b"C"]
    assert played["greedy"][0, 0] == b"U"
    np.testing.assert_array_equal(seen[1][0, 16:20], W.signal(*start, "D", inputs["lights"][0, 0]))
    assert np.all(seen[1][0, 20:24] == W.draw(7, 7, 2))


def test_prefix_check_includes_the_first_changed_move():
    greedy = dict(actions=np.array([[b"U", b"D"]]), brightness=np.ones((1, 2, 5)),
                  familiarity=np.zeros((1, 2, 5)))
    rows = {k: np.repeat(v, pilot.TAPES, axis=0) for k, v in greedy.items()}
    rows["greedy"] = rows["actions"].copy()
    rows["actions"][0, 0] = b"C"
    rows["brightness"][0, 1, 0] = 0.
    pilot.matched(rows, greedy)
    rows["brightness"][0, 0, 0] = 0.
    with pytest.raises(AssertionError):
        pilot.matched(rows, greedy)
