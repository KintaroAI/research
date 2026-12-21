"""Tasks 00241–243. Rotate a 16-letter permutation through a 4 × 4 page."""
import numpy as np

from printed_exam import OPEN
from world.printed_world import ALPHABET, glyphs

LETTERS = "abcdefghijklmnop"
DIRECTIONS = {"right": 1, "left": -1}
AGE, LENGTH, EXAMPLES = 7, 500, 32
SAVES = (0, 3000, 12000, 24000, 48000)
RETURN = SAVES + (50000, 54000)


def tiles():
    return glyphs(16)[[ALPHABET.index(letter) for letter in LETTERS]]


def render(ids):
    """Accept either a batch of pages or a single length-16 page."""
    ids = np.asarray(ids)
    if ids.shape[-1:] != (16,) or ids.dtype.kind not in "iu" or (ids < 0).any() or (ids > 15).any():
        raise ValueError("Expected 16 letter indices per page")
    blocks = tiles()[ids].reshape(-1, 4, 4, 16, 16)
    return blocks.transpose(0, 1, 3, 2, 4).reshape(*ids.shape[:-1], 64, 64)


def episode(index):
    """Use fresh boards throughout the reversal and return, without a direction input."""
    if not 0 <= index < 204:
        raise ValueError("Unregistered episode")
    first = np.random.default_rng([241, 1, index]).permutation(16).astype(np.uint8)
    sign = -1 if 96 <= index < 192 else 1
    offsets = sign*(np.arange(LENGTH)//AGE)
    return first[(np.arange(16)-offsets[:, None]) % 16]


def exam(test):
    """The same current pages and different evidence of direction in the past."""
    boards = []
    for recording in OPEN:
        rng = np.random.default_rng([241, 2, recording])
        boards.extend(rng.permutation(16) for _ in range(EXAMPLES))
    current = np.asarray(boards, dtype=np.uint8)

    def at(times):
        turns = DIRECTIONS[test]*((np.arange(AGE)[:, None]+times)//AGE)
        ids = (np.arange(16)-turns[..., None]) % 16
        return np.ascontiguousarray(current[:, ids].transpose(1, 0, 2, 3))

    return dict(history=at(np.arange(-23, 1)), future=at(np.arange(1, 9)),
                recordings=np.repeat(OPEN, EXAMPLES))


def disjoint():
    """Canonicalize with 'a' first to reject repeated boards up to rotation."""
    boards = [episode(i)[0] for i in range(204)]
    boards.extend(exam("right")["history"][0, :, -1])
    unique = {np.roll(page, -int(page.argmin())).tobytes() for page in boards}
    if len(unique) != len(boards):
        raise ValueError("Overlapping training or evaluation rotations")
