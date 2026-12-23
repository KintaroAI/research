import numpy as np
import pytest

import blindfive
import blindonce
import liveonce


@pytest.mark.parametrize("arm", blindonce.ARMS)
def test_random_draws_fixed_update_opportunities(arm):
    costs = np.random.default_rng(1).random((2999, 5, 2), dtype=np.float32)
    picks, updates = blindonce.decisions(arm, costs, 16, 48000)
    dense, _ = blindfive.decisions(arm, 1-costs, 16, 48000)
    _, sparse = liveonce.decisions("Quarter", costs, 16, 48000)
    np.testing.assert_array_equal(picks, dense)
    np.testing.assert_array_equal(updates < 5, sparse < 5)
    writer = blindonce.Router(arm)
    for i, k in enumerate(picks):
        assert writer.observe(costs[i]) == k
        assert writer.write() == k
        assert all(writer.write() == 5 for _ in range(15))
