"""A privileged shift check can find weak structure even when glyphs disappear."""
import numpy as np

from folio_check import BACKGROUND, LETTERS
from longthird_letters import measure
from shift_scores import targets


def test_separate_faint_shift_from_readable_letters_and_ties():
    last = targets("right")[1]["copy"].reshape(-1, 16)[:4]
    correct = np.roll(last, 1, axis=1)
    answers = np.stack((last[0], correct[1], correct[2], last[3]))
    images = LETTERS[answers].reshape(4, 4, 4, 16, 16).swapaxes(2, 3).reshape(4, 64, 64)
    images[2] = BACKGROUND + (images[2]-BACKGROUND)//5
    images[3] = BACKGROUND
    row = measure(images, last, correct)
    assert row["correct"] == row["copy"] == 16
    assert row["blank"] == 32 and row["tied"] == 0
    assert row["nearest_shift"] == [1, 2]+14*[0]
    assert row["board_ties"] == 1
