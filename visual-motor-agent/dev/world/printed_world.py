"""Task 00234. A printed passage on a 64 by 64 screen, one character per tick."""
import hashlib
from pathlib import Path

import numpy as np

from .printed_glyphs import ALPHABET, BACKGROUND, glyphs
from .text_world import DEFAULT_CORPUS

CORPUS_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
BLANK = len(ALPHABET)
SIZE = 64


def corpus(split, path=DEFAULT_CORPUS):
    """Use the same byte offsets as TextWorld. No wrapping between splits."""
    if split not in ("train", "val"):
        raise ValueError("Expected train or val")
    data = Path(path).expanduser().read_bytes()
    if hashlib.sha256(data).hexdigest() != CORPUS_SHA256:
        raise ValueError("Expected the archived Tiny Shakespeare input")
    cut = int(0.9 * len(data))
    part = data[:cut] if split == "train" else data[cut:]
    lookup = np.full(256, BLANK, dtype=np.uint8)
    lookup[np.frombuffer(ALPHABET.encode("ascii"), np.uint8)] = np.arange(BLANK)
    codes = lookup[np.frombuffer(part, np.uint8)]
    if (codes == BLANK).any():
        raise ValueError("Unknown character")
    return codes


def render(codes, cell=8):
    """Start a clean page. Return [ticks,64,64] uint8. Only the prefix is visible."""
    codes = np.asarray(codes)
    if (codes.ndim != 1 or not codes.size or codes.dtype.kind not in "iu"
            or codes.min() < 0 or codes.max() >= BLANK):
        raise ValueError("Expected a nonempty passage of character IDs")
    letters = glyphs(cell)
    side = SIZE // cell
    page = side**2
    paper = np.full((1, cell, cell), BACKGROUND, dtype=np.uint8)
    tiles = np.concatenate((letters, paper))
    # Fill full and partial pages, then mask cells strictly after the current tick.
    pages = np.pad(codes, (0, -len(codes) % page), constant_values=BLANK).reshape(-1, page)
    starts, positions = np.divmod(np.arange(len(codes)), page)
    visible = np.where(np.arange(page) <= positions[:, None], pages[starts], BLANK)
    cells = tiles[visible].reshape(-1, side, side, cell, cell)
    return cells.transpose(0, 1, 3, 2, 4).reshape(-1, SIZE, SIZE)


class PrintedWorld:
    """Read contiguous episodes inside one split. Evaluation labels stay out of frames."""
    def __init__(self, split, cell=8, path=DEFAULT_CORPUS):
        glyphs(cell)
        self.cell = cell
        self.codes = corpus(split, path)

    def episode(self, start, length=500):
        if start < 0 or length < 1 or start + length > len(self.codes):
            raise ValueError("Passage outside this split")
        return render(self.codes[start:start+length], self.cell)
