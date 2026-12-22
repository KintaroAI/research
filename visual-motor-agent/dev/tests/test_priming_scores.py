"""Reader parity, horizon alignment and paired denominators for task 00280."""
import json

import numpy as np
import pytest

import cross_data
import cross_discs
from folio_eval import decode
import priming_data
import priming_scores as S
from world.printed_world import BACKGROUND, BLANK


def forecasts():
    return tuple(cross_data.render(cross_data.exam(k)["future"][:, :, 6:8]
                                   .reshape(896, 2, 16)) for k in ("A", "D"))


def test_batched_reader_matches_every_cell_including_ties():
    rng = np.random.default_rng(280)
    frames = rng.integers(0, 256, (257, 64, 64), dtype=np.uint8)
    frames[0] = BACKGROUND
    # Each 2x2 block has mean exactly halfway between paper and ink.
    # Any glyph and blank have equal error on this grid.
    frames[1, ::2] = 22
    frames[1, 1::2] = 225
    frames[-1] = forecasts()[0][0, 0]
    reference, _ = decode(frames[:, None], np.broadcast_to(np.arange(16), (257, 1, 16)))
    np.testing.assert_array_equal(S._read(frames), reference[:, 0], strict=True)
    assert (reference[:2] == BLANK).all()


def test_split_ages_horizons_and_conflicts():
    a, d = forecasts()
    a[:128, 0] = d[:128, 0]
    d[128:256, 0] = a[128:256, 0]
    # Leave +8 correct for age zero and ruin every unused +8 image.
    a[128:, 1] = d[128:, 1] = BACKGROUND
    got = S.letter_score(a, d)
    assert got["counts"] == dict(
        A=dict(hits=14336-1907, n=14336), D=dict(hits=14336-1907, n=14336),
        joint=dict(hits=5*1907, n=13349), age0=dict(hits=0, n=1907),
        age0_8=dict(hits=1907, n=1907), other=dict(hits=5*1907, n=11442))
    assert got["other"] == 100*5/6 and got["joint"] == 100*5/7
    a[:128, 1] = d[:128, 1]
    assert S.letter_score(a, d)["age0_8"] == 0
    assert S.letter_score(d, d)["joint"] == 0


def test_order_requires_both_members_of_each_pair():
    history, future = priming_data.test("O")
    pages = future[:, 6].copy()
    assert S.order_score(pages) == 100.
    # The first two images are four frames apart. A common suffix or
    # repeating one prediction for both histories cannot identify the order.
    pages[0, :16, :16] = history[0, 4, :16, :16]
    assert S.order_score(pages) == 100*4095/4096
    pages[1::2] = pages[::2]
    assert S.order_score(pages) == 0.


def test_complete_scores_and_batched_food_reader():
    history, future = cross_discs.cases()
    mixed = history[:, -1].copy()
    mixed[::3] = future[::3, 7]
    mixed[1::3] = 0
    reference = cross_discs.read(np.arange(1024), mixed)["food"]
    assert (reference["n"] == 2).all()
    np.testing.assert_array_equal(S._food_hits(mixed), reference["hits"], strict=True)
    a, d = forecasts()
    pages = dict(A=a, D=d, O=priming_data.test("O")[1][:, 6], Discs=history[:, -1])
    row = S.score(pages)
    assert row == json.loads(json.dumps(row, allow_nan=False))
    assert set(row) == set(row["counts"]) | {"counts"}
    assert row["counts"]["order"] == dict(hits=4096, n=4096)
    assert row["counts"]["Discs"] == dict(hits=22, n=2048)
    assert row["Discs"] == 100*22/2048
    assert all(row[k] == 100. for k in row["counts"] if k != "Discs")


def test_reject_wrong_views_and_nonbyte_images():
    dummy = np.broadcast_to(np.uint8(0), (896, 2, 64, 64))
    with pytest.raises(ValueError, match="A forecasts"):
        S.letter_score(dummy[:, 0], dummy)
    with pytest.raises(ValueError, match="D forecasts"):
        S.letter_score(dummy, np.broadcast_to(0., dummy.shape))
    with pytest.raises(ValueError, match="O forecasts"):
        S.order_score(dummy[:511, 0])
    with pytest.raises(ValueError, match="Discs forecasts"):
        S.score(dict(A=dummy, D=dummy, O=dummy[:512, 0], Discs=dummy))
    with pytest.raises(ValueError, match="A, D, O"):
        S.score(dict(A=dummy, D=dummy))
