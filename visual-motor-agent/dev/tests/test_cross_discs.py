"""Open Discs controls plus small synthetic detector tests for task 00256."""
import hashlib
import json

import numpy as np
import pytest

import cross_discs as D


def test_open_inputs_and_copy_control():
    h, f = D.cases()
    assert D.cases()[0] is h and D.cases()[1] is f
    assert h.shape == (1024, 24, 64, 64) and f.shape == (1024, 8, 64, 64)
    assert h.dtype == f.dtype == np.uint8
    assert D.OPEN == (1001, 3001, 3002, 3003)
    assert hashlib.sha256(h).hexdigest() == "7898754d5429fa3d32a0ca44135cc2ff7401931b5d3177d2404a78cdf1171a16"
    assert hashlib.sha256(f).hexdigest() == "4c180ebb2a53fc4252b72edf5692e2f1ff1cf41f1a7faba8890c1d11a0bcc74d"
    copy = D.score(np.broadcast_to(h[:, -1:], f.shape))
    actual = D.score(f)
    assert json.loads(json.dumps(copy, allow_nan=False)) == copy
    for kind, expected in (("food", [4, 6, 5, 7]), ("poison", [11, 11, 10, 13])):
        assert actual[kind]["hits"] == actual[kind]["n"] == 2048
        assert actual[kind]["held"] == 1 and actual[kind]["lost"] == 0
        got = copy[kind]
        assert [got["recordings"][str(seed)]["hits"] for seed in D.OPEN] == expected
        assert got["held"] == sum(expected)/2048 and got["misses"] == got["lost"] == 0


def test_read_keeps_order_and_distinguishes_missing_from_displaced(monkeypatch):
    def recording(seed):
        return seed, np.repeat(np.arange(16), 16), np.tile(np.arange(200, 2100, 125), 16)

    def detector(seed, episode, start, pixels):
        # Each row should be scored against the +8 target using the one-step reader.
        assert seed in (1001, 3003)
        np.testing.assert_array_equal(episode, [1, 1] if seed == 1001 else [15])
        np.testing.assert_array_equal(start, [332, 332] if seed == 1001 else [2082])
        assert pixels.shape == (len(episode), 1, 64, 64)
        d = np.array([2., 2.01, np.nan, 1.])[:, None, None]
        d = np.broadcast_to(d, (4, len(episode), 1))
        found = np.ones_like(d, dtype=bool)
        found[0, :, 0] = pixels[:, 0, 0, 0] == 1
        found[3] = False
        return d, found, ["food", "food", "poison", "poison"]

    monkeypatch.setattr(D, "_recording", recording)
    monkeypatch.setattr(D.W, "read_things", detector)
    pixels = np.zeros((3, 64, 64), np.uint8)
    pixels[1:] = 1
    counts = D.read([17, 1023, 17], pixels)
    assert counts["food"]["n"].tolist() == [2, 2, 2]
    assert counts["food"]["hits"].tolist() == [0, 1, 1]
    assert counts["food"]["misses"].tolist() == [1, 0, 0]
    assert counts["poison"]["n"].tolist() == counts["poison"]["misses"].tolist() == [1, 1, 1]


def test_score_uses_only_plus_eight_and_weights_recordings_equally(monkeypatch):
    def detector(indices, images):
        np.testing.assert_array_equal(indices, np.arange(1024))
        assert (images == 8).all()
        n = np.where(indices < 256, 1, 2)
        hits = (indices < 256).astype(int)
        return {k: dict(n=n, hits=hits, misses=n-hits) for k in D.KINDS}

    monkeypatch.setattr(D, "read", detector)
    ticks = np.arange(1, 9, dtype=np.uint8)[None, :, None, None]
    result = D.score(np.broadcast_to(ticks, (1024, 8, 64, 64)))
    assert result["food"]["n"] == 1792 and result["food"]["hits"] == 256
    assert result["food"]["held"] == .25 and result["food"]["lost"] == .75


def test_bad_inputs_rejected_before_generation():
    with pytest.raises(ValueError, match="open recording"):
        D._recording(-1)
    for indices in ([-1], [1024], [3.5], [[0]], [1, 2]):
        with pytest.raises(ValueError, match="indices"):
            D.read(indices, np.zeros((1, 64, 64), np.uint8))
    for shape, dtype in (((1024, 7, 64, 64), np.uint8), ((1024, 8, 64, 64), np.float32)):
        with pytest.raises(ValueError, match="eight-frame"):
            D.score(np.broadcast_to(np.zeros(1, dtype), shape))
