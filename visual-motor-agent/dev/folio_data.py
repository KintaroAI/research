"""Task 00239. Two display rates with the same held-out continuation."""
import numpy as np

from printed_exam import OPEN, windows
from world.printed_world import ALPHABET, DEFAULT_CORPUS, corpus as read_corpus, glyphs, render

ARMS = ("Char", "Page")
SAVES = (0, 3000, 12000, 24000, 48000)
EPISODE, OFFSET, CELL = 500, 200000, 16
WIDTH = {"Char": 1, "Page": 16}


def pages(ids):
    """Each complete group of 16 consecutive characters fills a new frame."""
    ids = np.asarray(ids)
    if (ids.ndim != 1 or not ids.size or ids.size % 16 or ids.dtype.kind not in "iu"
            or ids.min() < 0 or ids.max() >= len(ALPHABET)):
        raise ValueError("Expected whole pages of 16 characters")
    tiles = glyphs(CELL)[ids].reshape(-1, 4, 4, CELL, CELL)
    return tiles.transpose(0, 1, 3, 2, 4).reshape(-1, 64, 64)


def episodes(arm, path=DEFAULT_CORPUS):
    codes = read_corpus("train", path)
    length = EPISODE * WIDTH[arm]
    end = OFFSET + SAVES[-1]*WIDTH[arm]
    if end > len(codes):
        raise ValueError("Training would cross the split")
    for start in range(OFFSET, end, length):
        piece = codes[start:start+length]
        yield pages(piece) if arm == "Page" else render(piece, CELL)


def exam(arm, corpus=DEFAULT_CORPUS):
    """A new frame and the next character start together for every paired origin."""
    val = read_corpus("val", corpus)
    width = WIDTH[arm]
    data = []
    for recording in OPEN:
        passages, origins = windows(recording)
        first = np.repeat(passages, 8) + 384 + (origins-23)
        if first.min() < 384 or (first+32*width).max() > len(val):
            raise ValueError("Outside held-out split")
        truth = val[first[:, None] + np.arange(32*width)].reshape(-1, 32, width)
        if arm == "Char":
            # Offset 360 keeps the last observation at the original zero-based phase.
            movies = np.stack([render(val[p+360:p+860], CELL) for p in passages])
            frames = movies[np.arange(len(first))[:, None]//8, origins[:, None]+np.arange(-23, 33)]
            cells = ((origins[:, None]+np.arange(1, 33)) % 16)[..., None]
        else:
            ids = val[first[:, None]+np.arange(-24*width, 32*width)]
            frames = pages(ids.ravel()).reshape(len(first), 56, 64, 64)
            cells = np.broadcast_to(np.arange(16), truth.shape)
        data.append(dict(history=frames[:, :24], future=frames[:, 24:], truth=truth, cells=cells,
                         starts=first, recordings=np.full_like(first, recording), last=val[first-1]))
    return {k: np.concatenate([d[k] for d in data]) for k in data[0]}
