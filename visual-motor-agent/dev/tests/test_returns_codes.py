import numpy as np
import pytest
from returns_codes import diagnostics


def test_constant_signs_can_hide_distinct_pre_activations():
    history = np.arange(3).reshape(3, 1, 1)
    logits = np.array([[30.,-20.],[30.,-21.],[31.,-21.]], dtype=np.float32)
    codes = np.tanh(logits)
    row = diagnostics(history, logits, codes, codes[:, :1])
    assert row == dict(histories=3, logits=3, codes=1, predictions=1,
                       saturated=6, total=6, min_abs_logit=20., max_abs_logit=31.)
    logits[0, 0] = 0
    assert diagnostics(history, logits, np.tanh(logits), history)["codes"] == 2
    logits[1,0] = np.inf
    with pytest.raises(ValueError):
        diagnostics(history, logits, codes, history)
