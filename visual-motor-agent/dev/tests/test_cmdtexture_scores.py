"""Synthetic texture, paired outcome and pass/fail checks for task 00455."""
import numpy as np
import pytest

import cmdtexture_scores as scores
import square_world

CODES = np.array(list("UDLRC"), "S1")


def frames():
    return np.broadcast_to(square_world.draw(0, 35), (5, 4, 64, 64)).copy()


def patch(x, i):
    return x[i, :, 4:12, 8+10*i:16+10*i]


def test_measure_scheduled_square_not_the_brightest():
    x = frames()
    x[:, :, 4:12, 8:56] = 255
    for i in range(5):
        patch(x, i)[:] = i
    mean, std, change = scores.texture(x, CODES)
    np.testing.assert_array_equal(mean, np.arange(5))
    assert np.all(std == 0) and np.all(change == 0)
    with pytest.raises(ValueError):
        scores.texture(x, np.full(5, b"?", "S1"))


def test_spatial_std_is_within_frame_change_is_signed_safe():
    x = frames()
    patch(x, 0)[:] = np.array([255, 0, 255, 0])[:, None, None]
    patch(x, 1)[:, :4] = 225
    patch(x, 2)[:] = square_world.lights(1, 42)[0]
    patch(x, 3)[:] = 181
    mean, std, change = scores.texture(x, CODES)
    np.testing.assert_allclose(mean, [127.5, 136.5, 180.75, 181, 48])
    np.testing.assert_allclose(std, [0, 88.5, 177*np.sqrt(3)/4, 0, 0])
    assert change[0] == 255 and change[1] == 0 and 0 < change[2] < 177


def test_off_keeps_scheduled_location_but_has_no_command():
    x, y = frames(), frames()
    patch(x, 3)[:] = 182
    starts = np.full((5, 12), -1, np.int16)
    starts[:, :2] = 0, 35
    counts = np.zeros(5, np.uint8)
    row = scores.score(x, y, starts, counts, CODES, "Off")
    assert row["lit"] == 0 and row["unlit"] == 5 and row["false_positive"] == 1
    assert row["command_mae"] is None
    assert row["square_mean"] == (182+4*48)/5
    assert row["square_mean"] == row["by_count"]["0"]["square_mean"]
    assert row["board_mae"] == 0 and row["pixel_mae"] > 0 and "history" not in row


def test_paired_outcomes_keep_recoveries_out_of_uninterrupted():
    uniform = np.array([[1, 1, 1, 1], [0, 1, 1, 1], [1, 1, 0, 0]], bool)
    speckled = np.array([[1, 1, 1, 1], [1, 1, 1, 1], [1, 0, 1, 0]], bool)
    row = scores.paired(uniform, speckled, np.array([0, 0, 1, 1]))
    assert row["endpoint"] == dict(both=1, win=1, loss=1, neither=1)
    assert row["uninterrupted"] == dict(both=0, win=1, loss=2, neither=1)
    assert row["by_count"]["0"]["endpoint"]["win"] == 1


def example_row(final, always, strict=792):
    return dict(clips=792, lit=792, unlit=0, false_positive=0, exact_clips=final,
                history=dict(board=dict(initial=792, retained=final, uninterrupted=always),
                             lit=dict(initial=792, retained=792), strict_command=dict(uninterrupted=strict)))


def test_useful_requires_both_noise_levels_no_uninterrupted_loss_and_every_command():
    def evaluate(changed):
        a = {"0": {"1000": example_row(540, 490)}, "25": {"1000": changed}}
        b = {s: {"1000": example_row(500, 490)} for s in a}
        return scores.decision(a, b)

    assert evaluate(example_row(540, 490))["useful"]
    assert not evaluate(example_row(539, 490))["useful"]
    assert not evaluate(example_row(540, 489))["useful"]
    assert not evaluate(example_row(540, 490, 791))["useful"]


def test_stability_distinguishes_absent_from_missing_commands():
    row = example_row(785, 760)
    assert scores.stability(row)["stable"]
    row["history"]["lit"].update(initial=0, retained=0)
    assert not scores.stability(row)["stable"]
    row.update(lit=0, unlit=792, false_positive=7)
    assert scores.stability(row)["stable"]
    row.update(false_positive=8)
    assert not scores.stability(row)["stable"]


def test_dim_but_brightest_one_pass_breaks_only_strict_command_history():
    starts = np.full((5, 12), -1, np.int16)
    starts[:, :2] = 0, 35
    counts = np.zeros(5, np.uint8)
    target = frames()
    for i in range(5):
        patch(target, i)[:] = 181
    dim = target.copy()
    patch(dim, 1)[:] = 100
    trace = {}
    for x in (dim, target):
        values = scores.boards.measure(x, target, starts, CODES)
        for key in scores.loop.COUNTS+scores.loop.FLAGS[:-1]+scores.loop.SUMS[:2]:
            trace.setdefault(key, []).append(values[key])
    trace.update(change=np.ones((2, 5), np.int32), board_change=np.zeros((2, 5), np.int32),
                 two_cycle=np.zeros((2, 5), bool))
    trace = {k: np.array(v) for k, v in trace.items()}
    truth = scores.loop.cohorts(trace, CODES != b"?")
    row = scores.score(target, target, starts, counts, CODES, "Uniform", trace, truth, 2)
    assert row["history"]["command"]["uninterrupted"] == 5
    assert row["history"]["strict_command"]["uninterrupted"] == 4
    assert row["history"]["strict_command"]["recovered"] == 1
    assert row["history"]["unlit"]["endpoint"] == 0
    assert row["square_std"] == row["square_change"] == 0
