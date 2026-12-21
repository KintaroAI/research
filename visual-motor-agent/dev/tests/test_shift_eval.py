import numpy as np
import pytest
import torch

import shift_data as D
import shift_eval as E


class Persist:
    def ahead_block(self, z):
        assert z.shape[1] == 6
        return torch.zeros_like(z[:, :2])


def test_separate_history_and_optical(tmp_path):
    row = D.exam("right")
    model = E.Symbols("cpu")
    with pytest.raises(ValueError):
        E.forecasts(model, Persist(), "Symbols", row["future"], "cpu")
    data = E.forecasts(model, Persist(), "Symbols", row["history"], "cpu")
    np.testing.assert_array_equal(data["direct"], np.tile(row["history"][:, :, -4:], (1, 1, 2, 1)))
    true = E.forecasts(model, None, "Symbols", row["future"], "cpu")
    np.testing.assert_array_equal(true["direct"], row["future"])
    np.testing.assert_array_equal(true["pixels"], D.render(row["future"]))
    file = tmp_path/"probe.npz"
    E.store(file, data, False)
    E.store(file, data, True)
    data["pixels"][0, 1, 2, 3, 4] ^= 1
    with pytest.raises(AssertionError):
        E.store(file, data, True)
