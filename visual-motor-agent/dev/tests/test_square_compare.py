"""Task 00426. Counts use paired trials and strict input dimensions."""
import numpy as np
import pytest

from square_compare import paired


def test_individual_changes_are_not_net_gains():
    old = np.zeros(180, dtype=np.int16)
    new = old.copy()
    old[:3] = (1, 5, 12)
    new[2:6] = (9, 2, 6, 11)
    assert paired(old, new) == dict(letters_only=2, squares_only=3, both=1, neither=174)
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        paired(old[:-1], new)
