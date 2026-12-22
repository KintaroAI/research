"""Task 00371. Distinguish strict agreement, spatial separation and local motion."""
import numpy as np
import pytest

import smooth_check as S


def bank():
    return dict(sums=np.eye(6, dtype=np.float32)[None, :4]*64,
                counts=np.full((1, 4), 64, np.int64), high=np.array([[0, 0, 64, 64]], np.int64),
                mapping=np.array([[0, 0, 1, 2]], np.uint8), chosen=np.full(31, 3, np.uint8))


def test_chunks_keep_eight_consecutive_frames_and_each_id_once():
    ids = S.chunk_order()
    assert ids.dtype == np.int64 and len(ids) == 4096
    np.testing.assert_array_equal(np.sort(ids), np.arange(4096))
    np.testing.assert_array_equal(np.diff(ids.reshape(-1, 8), axis=1), 1)
    assert ids[::8][:3].tolist() == [2832, 3688, 3136]
    assert S.S.neighbors(ids) == dict(forward=3584, reverse=0, adjacent=3584)


def test_same_24_destinations_and_signed_8_frame_differences():
    x = np.zeros((32, 1, 1), np.uint8)
    x[0] = 255
    assert S.distances(x) == (0, 255/24)
    x[7] = 120
    assert S.distances(x) == (120/24, 375/24)
    x[-1] = 12
    assert S.distances(x) == (132/24, 387/24)
    with pytest.raises(ValueError, match="32 images"):
        S.distances(x[1:])


def test_constant_or_equality_cannot_pass_exception():
    assert not S.smooth(0., 0.) and not S.smooth(1., 2.)
    assert S.smooth(1., 2.00001)
    assert S.distances(np.arange(32, dtype=np.uint8)[:, None, None]) == (1., 8.)


def test_geometry_is_still_recorded_when_continuity_rejects():
    frames = np.zeros((95, 1, 1), np.uint8)
    frames[63:, 0, 0] = np.arange(32)
    features = np.eye(6)[[4, 5]*32]
    r, tests = S.route(frames, features, np.ones(64, bool), bank(), (0, 32, 64))
    assert r["isolated"].sum() == 2 and r["rejected"].sum() == 1
    assert r["near"][31] == r["far"][31] == 0
    assert r["near"][63] == 1 and r["far"][63] == 8
    assert r["cede"][63] and not r["cede"][31] and r["held"].sum() == 63
    assert [t["smooth"] for t in tests] == [False, True]
    assert [t["accepted"] for t in tests] == [False, True]
    assert not any(t["strict"] for t in tests)
    np.testing.assert_array_equal(np.flatnonzero(r["near"] != -1), [31, 63])


def test_strict_acceptance_stays_sufficient():
    x = np.eye(6)[[4]*32]
    r, tests = S.route(np.zeros((63, 1, 1), np.uint8), x, np.ones(32, bool), bank(), (0, 32))
    assert not tests[0]["smooth"] and tests[0]["strict"] and r["cede"][31]


def test_retaining_order_is_separate_from_chunk_transfer():
    arms = dict(Ordered=dict(cede=75, tests=[dict(mixed=0)], changed_choices=0, changed_writes=0),
                Random=dict(cede=None), Chunks=dict(cede=75))
    assert S.verdict(arms) == dict(ordered=True, paired=True, transfer=False, advance=False)
    arms["Chunks"]["cede"] = None
    assert S.verdict(arms)["advance"]
    arms["Ordered"]["changed_writes"] = 1
    assert not S.verdict(arms)["paired"]
