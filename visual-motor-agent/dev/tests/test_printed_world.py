"""Task 00234. Causality, page cuts, held-out indexing and score controls."""
import hashlib

import numpy as np
import pytest

import world.printed_world as W
from printed_exam import OPEN, PrintedExam, windows
from printed_read import HORIZONS, read


@pytest.mark.parametrize("cell", [8, 16, 32])
def test_letters_enter_only_when_due(cell):
    codes = np.arange(136) % W.BLANK
    frames = W.render(codes, cell)
    assert frames.shape == (len(codes), 64, 64)
    assert frames.dtype == np.uint8
    ticks = np.arange(len(codes))
    ids, clear = read(frames, ticks, cell)
    assert clear.all() and np.array_equal(ids, codes)
    assert np.array_equal(frames[:41], W.render(codes[:41], cell))
    changed = codes.copy()
    changed[41:] = 0
    assert np.array_equal(W.render(changed, cell)[:41], frames[:41])
    side = 64 // cell
    for t in ticks:
        j = t % side**2
        cells = frames[t].reshape(side, cell, side, cell).transpose(0, 2, 1, 3)
        cells = cells.reshape(-1, cell, cell)
        assert (cells[j+1:] == W.BACKGROUND).all()
        assert np.array_equal(cells[:j+1], W.glyphs(cell)[codes[t-j:t+1]])
    paper = np.full_like(frames, W.BACKGROUND)
    ids, clear = read(paper, ticks, cell)
    assert np.all(ids == W.BLANK) and not clear.any()


def test_held_out_ranges_and_phases():
    seen = set()
    for seed in OPEN:
        passages, origins = windows(seed)
        assert origins.min() >= 23 and origins.max()+32 < 500
        for n in (64, 16):
            assert np.all(np.bincount(origins % n) == 128 // n)
        for start in passages:
            positions = set(range(start, start+500))
            assert start >= 0 and start+500 <= 111540
            assert positions.isdisjoint(seen)
            seen.update(positions)
    with pytest.raises(ValueError):
        windows(-1)


def test_disjoint_corpus_and_no_wrap(monkeypatch, tmp_path):
    path = tmp_path / "fixture.txt"
    text = ("A" * 900 + "B" * 100).encode()
    path.write_bytes(text)
    monkeypatch.setattr(W, "CORPUS_SHA256", hashlib.sha256(text).hexdigest())
    train = W.PrintedWorld("train", path=path)
    other = W.PrintedWorld("val", path=path)
    assert np.all(train.codes == W.ALPHABET.index("A")) and len(train.codes) == 900
    assert np.all(other.codes == W.ALPHABET.index("B")) and len(other.codes) == 100
    assert np.array_equal(other.episode(80, 20), W.render(other.codes[-20:]))
    for start, length in ((-1, 1), (0, 0), (0, 101), (100, 1)):
        with pytest.raises(ValueError):
            other.episode(start, length)
    path.write_bytes(text+b"B")
    with pytest.raises(ValueError):
        W.corpus("train", path)


@pytest.mark.parametrize("cell", [8, 16])
def test_perfect_and_copy_forecasts(monkeypatch, tmp_path, cell):
    # A synthetic repetitive text deliberately lets copying score after a page cut.
    path = tmp_path / "fixture.txt"
    data = b"A" * 1_100_000
    path.write_bytes(data)
    monkeypatch.setattr(W, "CORPUS_SHA256", hashlib.sha256(data).hexdigest())
    exam = PrintedExam(1001, cell, path)
    frames = exam.observed()
    assert frames.shape == (128, 24, 64, 64)
    future = exam.frames[exam.episodes[:, None], exam.origins[:, None] + np.arange(1, 33)]
    good = exam.score(future)
    bad = exam.score(np.broadcast_to(frames[:, -1:], future.shape))
    for h in HORIZONS:
        score = good[h]
        assert score["all"]["model"]["clear_correct"] == 128
        crossed = score["crossed_page"]["model"]["total"]
        assert crossed == 128 * min(1, h/(64//cell)**2)
        assert score["all"]["copy"]["correct"] == crossed
        assert score["new"]["copy"]["correct"] == 0
        assert bad[h]["new"]["model"]["correct"] == 0
        assert score["all"]["bigram"]["correct"] == 128
        assert score["all"]["frequency"]["correct"] == 128
