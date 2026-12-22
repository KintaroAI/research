"""Checks of order labels, routing errors and frozen pixels in the returning stream."""
import numpy as np
import pytest

from shift_data import render
import stream_audit as A
import stream_scores as S


def test_direction_and_marker_from_input_images():
    import stream_data

    labels = {}
    for key in ("R", "N", "S"):
        x, future = next(stream_data.test(key))
        labels[key] = A.answers(x, key)
        np.testing.assert_array_equal(labels[key], A.read(future[:, 6]))
    np.testing.assert_array_equal(labels["R"][::2], labels["N"][1::2])
    np.testing.assert_array_equal(labels["R"]+2, labels["S"])
    with pytest.raises(ValueError, match="marker"):
        A.answers(x, "N")
    x[1, 12] = 0
    with pytest.raises(ValueError, match="ordering"):
        A.answers(x, "S")


def test_missed_recruitment_and_false_positive_are_findings():
    original = {k: np.zeros(s, np.uint8) for k, s in A.SHAPES.items()}
    pages = {k: x.copy() for k, x in original.items()}
    mask = np.full(7936, -1, dtype=np.int8)
    for t in (0, 500):
        _, wrong, changed = A.routing(mask, t, pages, original)
        assert not any(wrong.values()) and not any(changed.values())
    mask[0] = 0
    mask[-1536:] = 3
    pages["A"][0, 1] = 7
    hist, wrong, changed = A.routing(mask, 3000, pages, original)
    assert hist["N"] == (1536, 0, 0) and hist["S"] == (0, 0, 1536)
    assert wrong["N"] == 1536 and wrong["A"] == 1 and wrong["S"] == 0
    assert changed["A"] == 1
    with pytest.raises(ValueError, match="at zero"):
        A.routing(mask, 0, pages, original)
    pages["D"][0, 1] = 7
    with pytest.raises(ValueError, match="D default"):
        A.routing(mask, 3000, pages, original)
    mask[1] = 1
    with pytest.raises(ValueError, match="slot vector"):
        A.routing(mask, 3000, pages, original)


def test_independent_recount_agrees_with_three_marker_scoring(monkeypatch):
    ids = np.broadcast_to((np.arange(1536) % 2)[:, None], (1536, 16))
    pages = dict(R=render(ids), N=render(1-ids), S=render(2+ids))
    labels = {k: A.read(x) for k, x in pages.items()}
    monkeypatch.setattr(S, "targets", lambda: labels)
    monkeypatch.setattr(A, "recount", lambda p, t: {"counts": {}})
    pages["N"][0] = pages["N"][1]
    pages["S"][-1, :16, :16] = pages["S"][-2, :16, :16]
    row = A.scores(pages, labels | dict(A=None, D=None, O=None))
    assert row == S.recall(pages)
    assert row["counts"]["all"]["hits"] == 12271 and A.accurate(row)
    row["gaps"]["16"]["counts"]["all"]["hits"] = 1843
    assert not A.accurate(row)
    row["gaps"]["16"]["counts"]["all"]["hits"] = 1844
    row["counts"]["all"]["hits"] = 11673
    assert not A.accurate(row)
