"""CPU checks of frozen square play, deterministic feedback and independent replay."""
import numpy as np
import pytest

import square_check as check
import square_eval as ev
import square_world as world


def test_independent_renderer_and_feedback():
    assert world.SCHEDULE == check.SCHEDULE
    np.testing.assert_array_equal(ev.play.trials(), check.base.trials()[0])
    np.testing.assert_array_equal(world.boards(), check.render())
    light = ev.feedback(396)
    np.testing.assert_array_equal(light, check.lights())
    assert ((light == 225).sum(axis=(-2, -1)) == 48).all()
    assert np.isin(light, [48, 225]).all()


def test_weak_winner_tie_and_summing_across_all_four_frames():
    frames = np.full((4, 8, 64, 64), 48, np.uint8)
    frames[0, 0, 4, 8] = 49
    frames[1, :4, 4:12, 18:26] = 100
    frames[1, 3, 4:12, 28:36] = 255
    frames[2, :3, 4:12, 18:26] = 100
    frames[2, 3, 4:12, 28:36] = 255
    frames[3, :4, 4:12, 38:46] = 225
    frames[3, :4, 4:12, 48:56] = 225
    frames[:, 4:, 4:12, 48:56] = 255
    patches = world.extract(frames)
    assert world.read(patches).tolist() == ["U", "D", "L", "?"]
    assert check.decode(patches).tolist() == [b"U", b"D", b"L", b"?"]


def test_deadlines_ties_and_history_follow_the_trial_id():
    starts = np.array([[0, 0, -1], [0, 7, 1], [0, 1, 2], [0, 6, 0]], np.int16)
    paths = ["C", "DRCUC", "?"*10+"RC"+"U"*10+"RC", "DC"+"?"*12]
    calls = iter(range(24))

    def predict(history):
        t = next(calls)
        # Lie about the board, light a patch only in the first forecast.
        rows = [p[t] for p in paths if t < len(p)]
        assert len(rows) == len(history)
        pixels = np.full((len(rows), 8, 64, 64), 13, np.uint8)
        for j, command in enumerate(rows):
            if command != "?":
                pixels[j, 0, 4, 8+10*"UDLRC".index(command)] = 14
        return pixels

    data = ev.rollout(starts, predict, ev.feedback(4), examples=(1, 3))
    assert data["hit"].tolist() == [[1, 0], [3, 5], [12, 24], [2, 0]]
    assert data["boards"][2, 12].tolist() == [1, 2]
    assert data["boards"][3, 14].tolist() == [6, 0]
    assert not data["forecasts"][1, 14:].any()
    replay = check.simulate(starts, data["squares"], check.render(), check.lights()[:4])
    for key, value in replay.items():
        np.testing.assert_array_equal(value, data[key])


def test_margin_threshold_is_descriptive_and_recount_rejects_wrong_pixels():
    def predict(history):
        pixels = np.full((len(history), 8, 64, 64), 48, np.uint8)
        pixels[1:, :4, 4:12, 8:16] = 49
        pixels[1, 0, 4, 8] = 48
        return pixels

    starts = ev.play.trials()
    data = ev.rollout(starts, predict, ev.feedback(len(starts)))
    images, light = check.render(), check.lights()
    row = check.recount(data, starts, images, light)
    assert row == ev.play.scores(data)
    diag = ev.diagnostics(data, row["held"])
    assert diag["ties"] == 1 and diag["weak"] == 2
    assert diag["constant"] == 179 and diag["aligned"]["U"] == 36
    assert diag["margin"] == (178+255/256)/180
    assert row["held"]["readable"] == 179
    data["squares"][30, 0, :, 2] = 225
    with pytest.raises(ValueError, match="Different reconstructed actions"):
        check.recount(data, starts, images, light)


def test_switch_and_return_thresholds():
    scores = {str(t): dict(held=dict(n=180, hit=0), seen=dict(n=180, hit=180))
              for t in world.SCHEDULE["Ordinary"]}
    for t, count in [(24000, 144), (48000, 171), (100000, 180), (100001, 144),
                     (100002, 143), (306000, 170), (312000, 171)]:
        scores[str(t)]["held"]["hit"] = count
    result = ev.decisions("Ordinary", scores)
    assert result["acquired"] and not result["retained"]
    assert result["first_below_80_at"] == 2
    assert result["initial"] == dict(eighty_at=24000, within_five_at=48000)
    assert result["return"] == dict(eighty_at=6000, within_five_at=12000)
    assert result["within_five_at"] == 12000
    assert ev.decisions("Fresh", scores) == dict(first_below_80_at=2)
