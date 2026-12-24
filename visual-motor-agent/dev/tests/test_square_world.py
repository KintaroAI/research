"""Check all layout choices and the boundary between demonstrations."""
import numpy as np
import pytest

import cursor_train as base
import cursor_world as old
import square_world as S
import square_train as train


def test_square_render_and_decision():
    lights = S.lights(5, S.LIGHT_SEED)
    assert np.all((lights == 225).sum(axis=(-2, -1)) == 48)
    assert np.all(np.isin(lights, [48, 225]))
    assert len(np.unique(lights.reshape(20, 64), axis=0)) == 20
    frames = np.empty((6, 8, 64, 64), np.uint8)
    frames[:, 4:] = 222
    for i, act in enumerate("UDLRC?"):
        frames[i, :4] = S.signal(9, 11, act, lights[i % 5])
        assert np.array_equal(frames[i, 0, 16:], old.draw(9, 11)[16:])
        for j in range(5):
            part = frames[i, :4, 4:12, 8+10*j:16+10*j]
            assert np.all(part == (lights[i] if i == j else 48))
    assert S.read(S.extract(frames)).tolist() == list("UDLRC?")
    frames[-1, 3, 4, 8] += 1
    assert S.read(S.extract(frames))[-1] == "U"
    frames[-1, 0, 4, 28] += 1
    assert S.read(S.extract(frames))[-1] == "?"
    with pytest.raises(ValueError):
        S.extract(frames[:, :4])
    with pytest.raises(ValueError):
        S.read(frames)


def test_training_book():
    teach = old.demonstrations(73, 42202)
    back = old.demonstrations(14, 42203)
    rows = np.concatenate([teach, back])
    windows = np.concatenate([base.windows(teach), base.windows(back)])
    ids = train.indices(windows)
    masks = S.lights(len(rows), S.LIGHT_SEED)
    images = train.render(S.boards().reshape(-1, 64, 64), windows[:, 6], masks)
    for i, (a, b, c, fresh) in enumerate(rows.astype(int)):
        if fresh:
            history = np.repeat(S.draw(a, b)[None], 24, axis=0)
        cmd = old.teacher(a, b)
        clip = S.signal(a, b, cmd, masks[i])
        after = np.repeat(S.draw(old.move(a, cmd), c)[None], 4, axis=0)
        actual = np.concatenate([history, clip, after])
        assert np.array_equal(images[ids[i]].reshape(32, 64, 64), actual)
        history = actual[8:]
