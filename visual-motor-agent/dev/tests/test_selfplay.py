"""Exercise causal command feedback separately from the full GPU lives."""
import numpy as np
import torch

import cursor_world
import selfplay_eval as assess
import selfplay_scores as scores
from selfplay_train import Game, commands, patches, result
import square_world as world


def test_unquantized_winner_and_tie():
    frames = torch.full((2, 8, 64, 64), 0.51)
    frames[0, 3, 11, 55] += 1.e-6
    frames[0, 4:, 4:12, 8:16] = 1.
    squares = patches(frames).numpy()
    assert commands(squares).tolist() == ["C", "?"]
    assert world.read(np.rint(255*squares).astype(np.uint8)).tolist() == ["?", "?"]


def test_game_supplies_all_pixels_outside_commands():
    current, following = (3, 5), (4, 5)
    raw = np.random.default_rng(7).random((4, 5, 8, 8), dtype=np.float32)
    lights = world.lights(1, 7)[0]
    for display in (None, lights):
        clip = result(current, following, raw, "R", display)
        assert clip.dtype == np.float32
        expected = np.repeat(world.draw(*current)[None].astype(np.float32), 4, axis=0)
        if display is None:
            for col, x in enumerate([8, 18, 28, 38, 48]):
                expected[:, 4:12, x:x+8] = raw[:, col]*255
        else:
            expected[:, 4:12, 38:46] = lights
            assert np.all((lights == 225).sum((1, 2)) == 48)
        np.testing.assert_array_equal(clip[:4], expected)
        np.testing.assert_array_equal(clip[4:], np.repeat(world.draw(*following)[None], 4, axis=0))
        assert not np.shares_memory(clip, raw)


def test_two_hits_and_timeout_yield_same_next_episode():
    fast, slow = Game(), Game()
    for _ in range(20):
        fast.start()
        slow.start()
        assert (fast.current, fast.next_goals) == (slow.current, slow.next_goals)
        for i in range(12):
            slow.act("?")
            assert slow.reset == (i == 11)
        while not fast.reset:
            fast.act(cursor_world.teacher(*fast.current))
        assert fast.hits == 2 and fast.current[1] == fast.next_goals[1]


def test_feedback_to_next_decision_uses_raw_square_and_actual_new_board():
    starts = np.array([[0, 1, 2], [3, 3, -1]], dtype=np.int16)
    calls = []

    def predict(history):
        calls.append(history)
        n = len(history)
        out = np.full((n, 8, 64, 64), .111, np.float32)
        x = 38 if len(calls) in (1, 3) else 48
        out[:, :4, 4:12, x:x+8] = .11101
        if n == 2:
            out[1, :4, 4:12, 48:56] = .9
        return out

    data = assess.raw_rollout(starts, predict, examples=[0, 1])
    assert data["hit"].tolist() == [[2, 4], [1, 0]]
    assert len(calls) == 4
    np.testing.assert_array_equal(calls[1][0, 16:20, 4:12, 38:46], np.float32(.11101)*np.float32(255))
    np.testing.assert_array_equal(calls[1][0, -1], world.draw(1, 1))
    paths = scores.raw_paths(starts, data["squares"], world.boards())
    for key, value in paths.items():
        np.testing.assert_array_equal(data[key], value, strict=True)
