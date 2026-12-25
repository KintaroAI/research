import numpy as np
import pytest
import torch

from cursormean_train import MEAN, MeanTeacher, average


def test_reward_nominal_mean():
    x = np.repeat(np.array([1., .1], np.float32), [52394, 47606])
    assert average(x) == MEAN == .571546
    assert average(x[::-1]) == MEAN
    x[-1] = .5
    with pytest.raises(ValueError):
        average(x)


def test_penalty_is_constant_even_on_consecutive_hits():
    student = torch.tensor([1.])
    teacher = MeanTeacher("Mean", torch.nn.Linear(1, 1, bias=False), student, 6)
    address = teacher.penalty.data_ptr()
    for t, hit in enumerate((True, True, False, True, False, False), 1):
        teacher.confirm(t, hit)
        teacher.record(t-1)
        assert teacher.until == 0 and teacher.penalty.data_ptr() == address
    torch.testing.assert_close(teacher.penalties, torch.full((6,), MEAN), rtol=0, atol=0)
    assert teacher.base_penalty == teacher.hit_penalty == MEAN
    teacher.follow(torch.tensor([3.]))
    assert teacher.net.weight.item() == pytest.approx(1.0002)
    assert not teacher.net.weight.requires_grad
