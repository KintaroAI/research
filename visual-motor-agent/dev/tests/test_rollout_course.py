"""Motion groups must partition only eligible targets, without using later ticks."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rollout_course as P


def test_straight_change_pause_and_ineligible_targets():
    exam = P.W.Exam(P.ENV, seed=3001, copies=6, ticks=6, starts=(2,))
    exam.state["ball"][..., 0] = np.arange(10, 16)
    exam.state["ball"][..., 1] = 15
    exam.state["live"][:] = True
    exam.state["ball"][1, 4:, 0] = [12, 11]
    exam.state["live"][2, 3] = False
    exam.state["live"][3, 1] = False
    exam.state["ball"][4, 5, 1] = 63
    exam.state["live"][5, 5] = False
    masks = P.paths(exam, (1, 2, 3))
    codes = np.array([1, 2, 3]) @ masks.reshape(3, -1)
    np.testing.assert_array_equal(codes.reshape(6, 3),
                                  [[1, 1, 1], [1, 2, 2], [0, 3, 3], [3, 3, 3], [1, 1, 0], [1, 1, 0]])
    avail = masks.any(0)[None]
    data = dict(available=avail, found=avail.copy(), dist=np.where(avail, 2., np.nan))
    data["found"][0, 0, 0] = False
    data["dist"][0, 1, 2] = 3
    hits, missed = P.count(data, masks)
    np.testing.assert_array_equal(hits, [[3, 3, 1], [0, 1, 0], [1, 2, 2]])
    np.testing.assert_array_equal(missed, [[1, 0, 0], [0, 0, 0], [0, 0, 0]])
    data["dist"][0, 5, 2] = 1
    with pytest.raises(AssertionError):
        P.count(data, masks)


def test_equal_exam_weight_and_empty_groups():
    masks = np.zeros((2, 3, 3, 1), bool)
    masks[0, 0, 0] = masks[1, 0, :] = True
    hits = np.zeros((2, 1, 2, 6, 3, 1), int)
    hits[0, 0, :, :, 0, 0] = 1
    rows = P.table(dict(arms=["A"], groups=P.GROUPS, ticks=[32], hits=hits, masks=masks))
    assert "| Straight | +32 | 4 | 50.00 |" in rows
    assert "| Changed | +32 | 0 | — |" in rows
