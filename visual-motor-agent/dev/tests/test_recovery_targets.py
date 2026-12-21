import numpy as np
import pytest

from recovery_targets import paired


def test_regained_tracks_identity_and_allows_a_second_loss():
    hits = np.array([[[1, 0], [1, 1]], [[0, 1], [1, 0]],
                     [[1, 1], [0, 0]], [[0, 1], [1, 1]],
                     [[1, 0], [1, 1]]], bool)
    assert paired(hits) == dict(hits=[3, 2, 2, 3, 3], lost=2, regained=[1, 1, 2],
                                from_start=[3, 1, 1, 2, 3])
    with pytest.raises(ValueError):
        paired(hits[:4])
    with pytest.raises(ValueError):
        paired(hits.astype(int))
