"""Matched off-route controls with and without stopping mistakes."""
import numpy as np
import pytest

import cursor_world
import cursorpractice_check as check
import cursorpractice_eval as ev
import square_check


def test_control_positions_are_reserved_and_never_on_the_teacher_path():
    standard = ev.play.trials()
    starts = ev.off_route(standard)
    assert ev.BLOCKS == check.BLOCKS and ev.CLEAR == check.CLEAR == (0, 75000, 100000)
    np.testing.assert_array_equal(starts, check.off_route(standard), strict=True)
    np.testing.assert_array_equal(starts[:, :2], standard[:180, :2], strict=True)
    reserved = set(map(tuple, check.block.trials()[:, 1:]))
    for cursor, goal, obstacle in starts:
        assert (goal, obstacle) in reserved
        assert all(c != obstacle for c, g in cursor_world.path(int(cursor), int(goal)))
    np.testing.assert_array_equal(ev.square_eval.feedback(396)[:180, :12],
                                  square_check.lights()[:180, :12], strict=True)


def predict_script(paths):
    t = 0

    def predict(batch):
        nonlocal t
        live = [p for p in paths if len(p) > t]
        assert len(live) == len(batch)
        pixels = np.zeros((len(live), 8, 64, 64), np.uint8)
        for k, path in enumerate(live):
            x = 8+10*"UDLRC".index(path[t])
            pixels[k, :4, 4:12, x:x+8] = 255
        t += 1
        return pixels

    return predict


def test_clear_controls_hit_click_errors_match_weights_and_reject_stale_data():
    starts = ev.play.trials()
    clear = ev.off_route(starts)
    teacher = ["".join(cursor_world.teacher(c, g) for c, g in cursor_world.path(int(x), int(y)))+"C"
               for x, y, _ in clear]
    empty = dict(starts=starts, hit=np.array([[len(p), 0] for p in teacher], np.int16),
                 actions=np.array([[p[0]] for p in teacher], "S1"))
    empty["hit"][2, 0] = 0
    paths = teacher.copy()
    paths[0], paths[1] = "C"*12, "C"+teacher[1]
    light = ev.square_eval.feedback(396)
    data = ev.block.rollout(clear, predict_script(paths), light[:180, :12])
    sha = "b"*64
    data["weights_sha256"] = np.array(sha)
    images = square_check.render()

    def read():
        return check.recount_clear(data, empty, images, light, sha)

    row = read()
    assert row == dict(n=180, hit=179, shortest=178, moves=sum(map(len, paths)), collisions=0,
                       collided=0, collision_free=179, recovered=0, reached=179, teacher=178,
                       first_click=2, changed=2, click_without=0, empty_hit=179, gained=1, lost=1)
    with pytest.raises(AssertionError):
        check.recount_clear(data, empty, images, light, "a"*64)
    with pytest.raises(AssertionError):
        check.recount_clear(data, empty, images, np.roll(light, 1, axis=0), sha)
    data["actions"][0, 0] = b"R"
    with pytest.raises(AssertionError):
        read()
    data["actions"][0, 0] = b"C"
    data["squares"][1, -1] = 1
    with pytest.raises(ValueError, match="padding"):
        read()
