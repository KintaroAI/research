import numpy as np
import pytest

import readfive


def test_identical_context_distinct_winners_and_ties():
    costs = np.array([[1, 7],[3, 2],[9, 1],[3, 2],[9, 1]], np.float32)
    batch = np.stack([costs, np.zeros_like(costs), costs[::-1]], axis=1)
    for reader, expected in [("Sum",[1,0,1]),("Latent",[0,0,4]),("Pixels",[2,0,0])]:
        result = readfive.choose(reader, batch)
        assert result.dtype == np.uint8 and result.tolist() == expected
    assert np.array_equal(batch[:,0], costs)


@pytest.mark.parametrize("cost", [np.nan, np.inf, -0.1])
def test_bad_inputs(cost):
    errors = np.ones((5,3,2), np.float32)
    errors[0,1,0] = cost
    with pytest.raises(ValueError):
        readfive.choose("Pixels", errors)


def test_only_three_predefined_readers():
    with pytest.raises(ValueError):
        readfive.choose("Oracle", np.ones((5,7,2),np.float32))
