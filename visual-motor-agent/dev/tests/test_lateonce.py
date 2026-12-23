import numpy as np
import pytest
import lateonce as L


@pytest.mark.parametrize("arm", L.ARMS)
def test_temporal_alignment(arm):
    scores = np.random.default_rng(397).random((2999, 5, 2), dtype=np.float32)
    p = L.Router(arm)
    ids, writes = L.decisions(arm, scores, 16, 48000)
    trace = []
    for t in range(32, 48001):
        if t % 16 == 0:
            i = (t-32)//16
            assert p.observe(scores[i]) == ids[i]
        trace.append(p.write())
    np.testing.assert_array_equal(trace, writes)
    times = np.flatnonzero(writes < 5)+32
    assert len(times) == 2999 and times[:3].tolist() == [40, 56, 72]
    assert times[-3:].tolist() == [47976, 47992, 48000]
    assert (writes[:469] < 5).sum() == 29
    np.testing.assert_array_equal(writes[writes < 5], ids)
