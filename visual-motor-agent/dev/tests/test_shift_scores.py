"""CPU-only checks using short synthetic rings and real printed glyphs."""
import json

import numpy as np
import pytest

import shift_scores as S
from world.printed_world import ALPHABET, BACKGROUND, glyphs


def movies(test):
    # Consecutive IDs make the sign of each temporal change explicit.
    t = np.arange(-23, 9)[None, None, :, None]
    phase = np.arange(7)[:, None, None, None]
    initial = np.arange(16)[None, None, None, :] + np.arange(S.STARTS)[None, :, None, None]
    direction = -1 if test == "right" else 1
    x = ((initial + direction*((t+phase)//7)) % 16).astype(np.uint8)
    return dict(history=x[:, :, :24], future=x[:, :, 24:])


def paint(ids):
    letters = np.array([ALPHABET.index(c) for c in S.LETTERS])
    tiles = glyphs(16)[letters[ids]].reshape(-1, 4, 4, 16, 16)
    return tiles.transpose(0, 1, 3, 2, 4).reshape(*ids.shape[:-1], 64, 64)


@pytest.fixture
def small(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "STARTS", 2)
    monkeypatch.setattr(S, "exam", movies)
    folder = tmp_path / "Run"
    folder.mkdir()
    return folder


def test_clock_and_one_step_controls(small, monkeypatch):
    for test in ("right", "left"):
        target, controls = S.targets(test)
        old = controls["copy"]
        assert np.array_equal(target[:, :, 0], controls["correct"])
        assert np.array_equal(target[:, :, 1], target[:, :, 0])
        assert np.array_equal(target[:6, :, 2], old[:6])
        assert np.array_equal(target[6, :, 2], target[6, :, 0])
        assert not (old == controls["correct"]).any()
        assert not (old == controls["opposite"]).any()
        times = np.broadcast_to(np.arange(1, 9), (7, 2, 8))
        np.testing.assert_array_equal(S.views(times)[:, 0, 1], np.arange(7, 0, -1))
    data = movies("right")
    monkeypatch.setattr(S, "exam", lambda test: data)
    data["future"][4, :, 2] = data["future"][4, :, 1]
    with pytest.raises(ValueError, match="age 4, offset 3"):
        S.targets("right")
    data["history"][1, 0, -1, 1] = data["history"][1, 0, -1, 0]
    with pytest.raises(ValueError, match="distinct"):
        S.targets("right")


def test_pixel_reader_all_templates_and_private_answers(small):
    direct = movies("right")["future"].astype(np.int64)
    pixels = paint(direct)
    pixels[..., :16, :16] = glyphs(16)[ALPHABET.index("q")]
    pixels[..., :16, 16:32] = BACKGROUND
    path = small / "sample.npz"
    np.savez(path, pixels=pixels, direct=direct)
    answers = S.predictions(path, "Symbols")
    ids, clear = answers["external"]
    assert (ids[..., 0] == ALPHABET.index("q")).all() and clear[..., 0].all()
    assert (ids[..., 1] == S.F.BLANK).all() and not clear[..., 1].any()
    row = S.summarize(*S.targets("right"), answers)["plus7"]
    assert row["external"]["blank"] == 14
    assert row["external"]["frame_clear"] == row["external"]["frame_correct"] == 0
    assert row["external"]["correct"] == row["external"]["clear_correct"] == 14*14
    assert row["direct"] == dict(total=224, correct=224, previous=0, opposite=0,
                                 frame_total=14, frame_correct=14)
    with pytest.raises(ValueError, match="fields"):
        S.predictions(path, "Pixels")
    for invalid in (direct.astype(np.uint8), direct[:, :, :-1], direct+16):
        np.savez(path, pixels=pixels, direct=invalid)
        with pytest.raises(ValueError, match="direct"):
            S.predictions(path, "Symbols")
    np.savez(path, pixels=pixels.astype(np.float32))
    with pytest.raises(ValueError, match="pixels"):
        S.predictions(path, "Pixels")


@pytest.mark.parametrize("mode,tests", [("Pixels", ["right"]), ("Symbols", ["right", "left"])])
def test_complete_run_uses_direction_specific_zero_forecasts(small, mode, tests):
    (small / "info.json").write_text(json.dumps(dict(mode=mode, saves=[0, 3000], tests=tests)))
    for test in tests:
        future = movies(test)["future"]
        wrong = movies("left" if test == "right" else "right")["future"]
        # The starting model always moves right. The later model moves left.
        for key, predictions in (("optical", future), ("forecast_0", movies("right")["future"]),
                                 ("forecast_3000", movies("left")["future"])):
            args = dict(pixels=paint(predictions))
            if mode == "Symbols":
                # Deliberately keep direct answers independent of the pixel scores.
                args["direct"] = (wrong if key == "forecast_0" else future).astype(np.int64)
            np.savez(small / f"{test}_{key}.npz", **args)
    report = S.tables(small.parent)
    path = small.parent / "summary.json"
    assert report == json.loads(path.read_text()) and report["uniform_rate"] == 1/16
    assert set(report["results"]) == set(tests) and report["letters"] == "abcdefghijklmnop"
    for test, rows in report["results"].items():
        assert rows["copy"]["plus7"]["external"]["correct"] == 0
        assert rows["copy"]["plus1"]["external"]["correct"] == 6*32
        assert rows["copy"]["ages"]["6"]["plus1"]["external"]["correct"] == 0
        assert rows["correct"]["onset"]["external"]["correct"] == 224
        assert rows["opposite"]["plus7"]["external"]["opposite"] == 224
        assert rows["optical"]["plus7"]["external"]["frame_clear_correct"] == 14
        assert "paired" not in rows["optical"]
        prior = rows["forecast_0"]["paired"]["external"]
        assert prior["both"] == (224 if test == "right" else 0)
        assert prior["gained"] == prior["lost"] == 0
        result = rows["forecast_3000"]
        outcome = "lost" if test == "right" else "gained"
        assert result["paired"]["external"][outcome] == 224
        assert result["ages"]["3"]["paired"]["external"][outcome] == 32
        if mode == "Symbols":
            assert result["paired"]["direct"] == dict(both=0, gained=224, lost=0, neither=0)
        else:
            assert set(result["plus7"]) == set(result["paired"]) == {"external"}
    stamp = path.stat().st_mtime_ns
    assert S.tables(small.parent) == report and path.stat().st_mtime_ns == stamp
    path.write_text("{}")
    with pytest.raises(ValueError, match="Different archived"):
        S.tables(small.parent)
    assert path.read_text() == "{}"


def test_invalid_registration_and_mixed_outcomes(small):
    for updates in ([1], [0, 4, 2], [0, 2, 2], []):
        (small / "info.json").write_text(json.dumps(dict(mode="Pixels", tests=["right"], saves=updates)))
        with pytest.raises(ValueError, match="checkpoints"):
            S.tables(small.parent)
    x = np.array([True, True, True, False, False])
    y = np.array([True, False, False, True, False])
    assert S.paired(x, y) == dict(both=1, gained=1, lost=2, neither=1)
