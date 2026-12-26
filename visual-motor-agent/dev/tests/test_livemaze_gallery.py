"""Task 00478. Native light strengths and real board alignment."""
import base64
from io import BytesIO

import numpy as np
from PIL import Image
import pytest

import livemaze_gallery as view
import mazecursor as maze


def fixture():
    lights = maze.strip.lights(3, 47891)[:, 0]
    starts = np.array([[0, 1, 64], [1, 5, 128]])
    plan = dict(starts=starts, lights=np.stack((lights, lights)))
    before = np.array([starts[0], [1, 1, 64], starts[1]])
    actual = np.array([[1, 1, 64], [1, 1, 64], [1, 5, 128]])
    actions = np.array([3, 4, 1])
    policy = np.stack([maze.frame(b, a, lights[k % 2]) for k, (a, b) in enumerate(zip(actions, before))])
    life = dict(before=before, actual=actual, game=np.array([0, 0, 1]), step=np.array([0, 1, 0]), policy=policy,
                outcome=np.flip(policy, axis=-1), hit=np.array([False, True, False]), timeout=np.zeros(3, bool),
                actions=actions)
    return life, plan


def test_light_units_and_ties():
    life, _ = fixture()
    q = view.events(life)
    assert q["powers"][0] == [48*64, 48*64, 48*64, 225*48+48*16, 48*64]
    assert q["kinds"] == ["Moved", "Hit", "Wall"]
    life["policy"][0, 4:12, 8:16] = life["policy"][0, 4:12, 38:46]
    with pytest.raises(AssertionError):
        view.events(life)
    life["actions"][0] = 0
    assert view.events(life)["actions"][0] == 0


def test_native_strip_command_and_pre_reset_result():
    life, plan = fixture()
    for j in (0, 1):
        part = view.segment(life, j, plan)
        arr = np.asarray(Image.open(BytesIO(base64.b64decode(part["pixels"])))).reshape(-1, 208, 64)
        assert arr.shape[0] == part["n"]
        for t, im in enumerate(arr):
            i = part["start"]+t
            a, lamp = life["actions"][i], plan["lights"][j, t]
            np.testing.assert_array_equal(im[:16], life["policy"][i, :16])
            np.testing.assert_array_equal(im[16:80], maze.frame(life["before"][i], a, lamp))
            np.testing.assert_array_equal(im[80:144], life["outcome"][i])
            np.testing.assert_array_equal(im[144:], maze.frame(life["actual"][i], a, lamp))
    life["step"][2] = 1
    with pytest.raises(AssertionError):
        view.segment(life, 1, plan)
