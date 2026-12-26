"""Task 00464. Check offline replay, lighting and matched examples on synthetic commands."""
import base64
import json
import zlib

import numpy as np
import pytest

import mazecursor as maze
import mazetemp_media as media
import square_world


def decode(text, dtype="u1"):
    return np.frombuffer(zlib.decompress(base64.b64decode(text)), dtype)


def example():
    p = dict(starts=np.array([[34, 35, 1 << 32]], np.int64), lengths=np.array([1]), confirm=np.array([True]),
             lights=square_world.lights(33, 46433)[:, 0][None], uniform=np.full((1, 32), 0.45))
    a = np.full((1, 32), -1, np.int8)
    a[0, :2] = (3, 4)
    totals = np.zeros((1, 32, 5), np.uint16)
    totals[0, 0, 3] = totals[0, 1, 4] = 14000
    return p, dict(actions=a, after=np.where(a >= 0, 35, -1).astype(np.int8), totals=totals,
                   hit=np.array([2], np.int16))


def test_packed_atlas_matches_raw_decisions_lamps_and_totals():
    p, data = example()
    runs = {key: data for key in media.KEYS}
    info = dict(arms={k: {} for k in runs}, selected=media.KEYS[1])
    html = media.dashboard(p, runs, info)
    d = json.loads(html.split('id="payload" type="application/json">')[1].split('</script>')[0])
    assert d["starts"][0][2] == 1 << 32
    tape = decode(d["tape"]).reshape(len(runs), 32)
    np.testing.assert_array_equal(tape[:, 0], 3*36+35)
    np.testing.assert_array_equal(tape[:, 1], 4*36+35)
    np.testing.assert_array_equal(tape[:, 2:], 255)
    np.testing.assert_array_equal(decode(d["totals"], "<u2").reshape(len(runs), 32, 5)[-1], data["totals"][0])
    light = np.unpackbits(decode(d["lamps"])).reshape(1, 33, 8, 8)
    np.testing.assert_array_equal(light, p["lights"] == square_world.ON)


def test_forecast_choice_check_is_sensitive_to_brightness_and_padding():
    p, data = example()
    media.check(p, "Greedy", data)
    media.check(p, "T050", data)
    data["totals"][0, 0, 2] = 14000  # Tie goes to the earlier command.
    with pytest.raises(AssertionError):
        media.check(p, "Greedy", data)
    data["actions"][0, -1] = 3
    with pytest.raises(AssertionError):
        media.check(p, "T050", data)


def test_trace_includes_initial_click_and_terminal_result():
    p, data = example()
    tr = media.trace(p, data, 0)
    assert tr["cells"] == [34, 35, 35] and tr["left"] == [1, 0, 0]
    assert media.event(tr, 1) == "Hit"
    for t, a in enumerate((4, 3, 4)):
        np.testing.assert_array_equal(tr["frames"][t], maze.frame((tr["cells"][t], 35, 1 << 32), a, p["lights"][0, t]))
    data["after"][0, 0] = 33
    with pytest.raises(ValueError, match="Mismatched saved moves"):
        media.trace(p, data, 0)


def test_examples_prefer_confirmation_include_losses_and_do_not_duplicate():
    p = dict(confirm=np.array([0, 1, 1, 1, 1, 1], bool), lengths=np.array([19, 13, 15, 20, 8, 9]))
    runs = dict(Greedy=dict(hit=np.array([0, 0, 16, 0, 20, 0])), T050=dict(hit=np.array([23, 17, 0, 32, 21, 0])))
    assert media.examples(p, runs, "T050") == [(1, "First gain"), (2, "First loss"), (3, "Longest gain"),
                                               (5, "Neither clicked")]
