"""Paired decisions and score shifts without loading a model."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import recenter_media as m


def test_single_offset_and_no_tie_reordering():
    scores = np.zeros((m.N, 4))
    scores[:, 3] = 1
    offset = np.array([1, 0, 0, 0])
    after = scores+offset
    before = np.full(m.N, 3)
    centered = np.zeros(m.N, int)
    m.check_scores(scores, offset, after, before, centered)
    with pytest.raises(ValueError, match="direction"):
        m.check_scores(scores, offset, after, before, before)
    after[4, 0] += .02
    with pytest.raises(ValueError, match="offset"):
        m.check_scores(scores, offset, after, before, centered)


def test_loss_and_gain_are_separate():
    labels = np.array([0, 0, 1, 3])
    fixed = np.array([0, 2, 2, 3])
    centered = np.array([3, 0, 1, 3])
    m.check_pairs(labels, fixed, centered, dict(gained=2, lost=1))
    with pytest.raises(ValueError, match="paired"):
        m.check_pairs(labels, fixed, centered, dict(gained=1, lost=0))


def test_two_direction_classifier_has_fifty_percent_ceiling():
    y = np.repeat(np.arange(4, dtype=np.uint8), [15, 15, 75, 75])
    pred = np.maximum(y, 2)
    c = np.zeros((4, 6), int)
    c[0, 2] = c[1, 2] = 15
    c[2, 2] = c[3, 3] = 75
    codes = m.check_metric(dict(confusion=c.tolist(), correct=150, balanced=50), y, pred)
    assert codes == "L"*105+"R"*75
