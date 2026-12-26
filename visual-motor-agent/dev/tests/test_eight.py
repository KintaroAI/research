"""Check frame conventions and the boundary between prediction and later supervision."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import cursor_world as cursor
import cursorblock_world as board
import eight as E


def test_stride_and_maturity():
    film = np.arange(-24, 28)
    with pytest.raises(ValueError):
        E.complete(film, 7)
    with pytest.raises(ValueError):
        E.complete(film, 29)
    for t in range(8, 29):
        window = E.complete(film, t)
        np.testing.assert_array_equal(window[:24], np.arange(t-32, t-8))
        np.testing.assert_array_equal(window[24:], np.arange(t-8, t))


def test_different_moves_and_one_square_per_result():
    actions = np.array([3, 1, 4, 3, 2, 1, 0, 4])
    lights = E.stream("play", 8)["lights"]
    images = np.stack([E.frame((i, 9, 12), a, lights[i]) for i, a in enumerate(actions)])
    np.testing.assert_array_equal(E.actions(images), actions)
    assert E.actions(images[2]) == 4
    for i, image in enumerate(images):
        np.testing.assert_array_equal(image[12:], board.draw(i, 9, 12)[12:])
    assert E.actions(board.draw(1, 3, 2)) == 0


def test_continuity_and_no_demonstrator_leakage():
    d, x = E.demonstrations(500)
    np.testing.assert_array_equal(x[:24], np.tile(board.draw(*d["before"][0]), (24, 1, 1)))
    np.testing.assert_array_equal(d["before"][1:], d["after"][:-1])
    np.testing.assert_array_equal(E.actions(x[24:]), d["actions"])
    held = set(map(tuple, cursor.splits()["held"][:, :2]))
    assert d["hit"].any() and not d["timeout"].any()
    for i, (c, g, b) in enumerate(d["before"].astype(int)):
        assert (c, g) not in held and b not in board.reserved(g)
        assert b not in {u for u, _ in cursor.path(c, g)}
        assert cursor.teacher(c, g) == cursor.COMMANDS[d["actions"][i]]
        np.testing.assert_array_equal(x[i+24, 12:], board.draw(*d["after"][i])[12:])


def test_timeout_and_click_are_exclusive():
    game = E.Game("play")
    c, g, b = game.current
    for _ in range(11):
        assert game.act(4) == (False, False)
        assert game.current == (c, g, b)
    assert game.act(4) == (False, True)
    assert game.current[0] == c and game.current[1] != g and game.current[2] != b
    game.current, game.used = (g, g, b), 11
    assert game.act(4) == (True, False)
    assert game.used == 0 and game.current[0] == g


def test_eight_predictions_with_no_outcome_input():
    seen = []
    def codes(video):
        seen.append(video.shape)
        return torch.zeros((1, 6, 64, 4, 4))
    def paint(future):
        assert future.shape == (1, 2, 64, 4, 4)
        return torch.arange(8).view(1, 8, 1, 1).expand(1, 8, 64, 64)/255
    codec = SimpleNamespace(codes=codes, paint=paint)
    net = SimpleNamespace(ahead_block=lambda past: past[:, :2])
    x = torch.zeros((1, 32, 64, 64), dtype=torch.uint8)
    with pytest.raises(ValueError):
        E.forecast(codec, net, x)
    y = E.forecast(codec, net, x[:, :24])
    assert seen == [(1, 24, 64, 64)] and y[0, :, 0, 0].tolist() == list(range(8))
