import numpy as np
import pytest
import torch

from cursorcold_train import ColdTeacher, MEAN, pack


def make(arm, demos=True):
    return ColdTeacher(arm, torch.nn.Linear(1, 1, bias=False), torch.ones(1), demos)


@pytest.mark.parametrize("arm", ["Mean", "Ramp", "Reward"])
def test_cold_schedule(arm):
    teacher = make(arm)
    for t in (1, 2, 3, 4, 5, 6, 10000, 19999, 20000, 20001, 100000):
        teacher.confirm(t, t == 2)
        expected = {"Mean": MEAN, "Ramp": MEAN*min(1., (t-1)/19999),
                    "Reward": .1 if 2 <= t <= 5 else 1.}
        assert teacher.penalty.item() == np.float32(expected[arm])
    assert teacher.rate == .0001
    assert not teacher.net.weight.requires_grad


def test_ramp_continues_at_full_value_in_play():
    ref = make("Ramp", demos=False)
    for t in (1, 2, 10, 100000):
        ref.confirm(t, True)
        assert ref.penalty.item() == np.float32(MEAN)


def test_packed_windows_preserve_every_command_frame_and_all_boards():
    rng = np.random.default_rng(2)
    clips = rng.integers(0, 256, size=(9, 4, 64, 64), dtype=np.uint8)
    clips[3:] = clips[3:, :1]
    ids = rng.integers(0, 9, size=(3, 8))
    bank, index = pack(clips, ids)
    np.testing.assert_array_equal(bank[index], clips[ids].reshape(3, 32, 64, 64))
    clips[4, 1, 12, 14] ^= 1
    with pytest.raises(ValueError):
        pack(clips, ids)
