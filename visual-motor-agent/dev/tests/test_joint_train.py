import pytest
import torch
import joint_train as J


@pytest.mark.parametrize("stride", J.STRIDES)
def test_every_new_and_stored_window_once_per_block(stride):
    ids = J.old_ids(stride)
    assert len(ids) == len(set(ids)) == 96//stride
    assert set(ids) <= set(range(0, 1920, 2))
    assert ids[:12] == J.R.OLD_A[:len(ids)]
    old = torch.arange(500)
    stream = []
    for ep in range(stride):
        new = torch.arange(500) + 500*(ep+1)
        for x in J.R.windows(new, ep, old, stride):
            assert x.shape == (1, 32) and x[0, -1]-x[0, 0] == 31
            stream.append(x[0, 0].item())
        assert len(stream) == J.steps((ep+1)*500, stride)
    assert stream[::stride+1] == list(range(469))
    assert [i for i in stream if i >= 500] == [500*n+j for n in range(1, stride+1) for j in range(469)]


def test_cost_and_stopping_points():
    assert J.steps(24000, 8) == 22512+2814
    assert J.steps(48000, 4) == 45024+11256
    assert J.CHECKS == (0, 500, 3000, 6000, 12000, 24000)
    with pytest.raises(ValueError):
        J.steps(31, 8)
    with pytest.raises(ValueError):
        J.old_ids(7)
