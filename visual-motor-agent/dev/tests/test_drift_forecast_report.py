"""Check matched loss contrasts, denominators and media alignment."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import drift_forecast as D
import drift_forecast_report as T
import drift_forecast_media as M
from drift_forecast_check import check_motion


def test_change_in_advantage_tests_shared_exams_only():
    hits = np.full((4, 2, 2, 4), 50)
    n = np.array([100, 100, 100, 101])
    hits[:, :, 1, :] += 5
    assert T.contrast(hits, n)["verdict"] == "unresolved"
    hits[:, :, 0, 1] -= 3
    result = T.contrast(hits, n)
    assert result["verdict"] == "smaller loss"
    assert result["change"][-1][1] == 3/101
    assert T.contrast(hits[:, :, ::-1], n)["verdict"] == "larger loss"
    hits[1, 0, 0, 1] += 1
    hits[3, 0, 0, 1] -= 1
    assert T.contrast(hits, n)["verdict"] == "unresolved"


def test_missing_detections_and_paused_ball():
    shape = (4, 2, 2, 4, 2, 5)
    d = np.zeros(shape)
    d[..., 0, 0] = np.nan  # Excluded.
    d[..., 0, 1] = 3       # Found outside tolerance.
    d[..., 0, 2] = 2       # Counts at the threshold.
    f = np.isfinite(d)
    f[..., 0, 3] = False   # Missed completely.
    valid = np.isfinite(d[:, 0, 0, 0])
    straight = np.zeros_like(valid)
    straight[:, 0, 1:3] = True
    raw = dict(kinds=np.tile(["ball", "paddle"], (4, 1)), dist=d, found=f, zero_dist=d, zero_found=f,
               eligible=valid, sq=np.full((4, 2, 2, 4, 5), 4096), straight=straight,
               pause=np.tile([True, False, False, False, True], (4, 1)))
    score = T.summarize(raw)
    for field, value in dict(accuracy=.5, missing=.25, still=.5, other=1, rmse=1, straight_n=2,
                             changed_n=1, pause_n=1, pause_hits=1, straight_hits=1, changed_hits=0).items():
        np.testing.assert_array_equal(score[field], value)
    raw["straight"][:, 0, -1] = True
    with pytest.raises(AssertionError):
        T.summarize(raw)


@pytest.mark.parametrize("world", ["discs", "court"])
def test_motion_subsets_use_full_fixed_interval(world):
    exam = D.W.Exam(D.environment(world), seed=3001, copies=3, ticks=180, starts=(50, 107))
    e, s = exam.regular()
    _, course, _, _ = D.W.on_course(exam, e, s-24, 32)
    pause = (~exam.state["live"][e[:, None], s[:, None]+np.arange(-25, 9)].all(1)
             if world == "court" else np.zeros(len(e), bool))
    check_motion(exam, e, s, course[..., -1], pause)
    with pytest.raises(AssertionError):
        check_motion(exam, e, s, ~course[..., -1], pause)


def test_movie_columns_use_each_matching_pixel_and_cutoff():
    truth = np.zeros((32, 64, 64), dtype=np.uint8)
    scenes = np.broadcast_to(np.arange(8, dtype=np.uint8).reshape(2, 4, 1, 1, 1), (2, 4, 32, 64, 64))
    for t in (0, 8, 16, 24, 31):
        image = M.frame("court", 2, truth, scenes, t)
        for a, g in np.ndindex(2, 4):
            y, x = 193+a*225, 360+231*g
            np.testing.assert_array_equal(image[y+90, x+90], a*4+g)
            observed = t < 24-D.GAPS[g]
            np.testing.assert_array_equal(image[y-1, x], (115,223,244) if observed else (255,189,115))
