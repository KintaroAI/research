import freshfive as F
import livecool
import livefive
import numpy as np


def test_equal_selection_and_independent_state():
    readers = [F.Router(a) for a in F.ARMS]
    assert readers[0] is not readers[1]
    reference = livefive.Router("Quarter")
    for scores in np.random.default_rng(395).random((100, 5, 2), dtype=np.float32):
        assert [r.observe(scores) for r in readers] == [reference.observe(scores)]*2


def test_unchanged_loss_timing_and_new_recording():
    assert F.Cooldown is livecool.Cooldown
    assert F.STRIDE == livecool.STRIDE
    assert F.FRAMES != livecool.FRAMES
    assert F.SEED == 395
