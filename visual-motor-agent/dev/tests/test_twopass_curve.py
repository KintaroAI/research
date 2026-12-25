import numpy as np
import pytest
from twopass_curve import counts, SAVES


def test_curve_separates_transient_errors():
    x = np.full((1000, 792), 4, np.uint8)
    x[2, :10] = 3
    summary = {str(i): dict(history=dict(board=dict(endpoint=792, uninterrupted=782 if i >= 3 else 792)))
               for i in SAVES}
    result = counts(x, summary)
    assert result[:4].tolist() == [[792, 792], [792, 792], [782, 782], [792, 782]]
    x[-1, 0] = 0
    with pytest.raises(ValueError, match="Mismatch"):
        counts(x, summary)
