import torch
from torch import nn
import pytest

from cursorteach_train import ARMS, Teacher


class Scalar(nn.Linear):
    def ahead_block(self, history):
        return self(history)


class Paint:
    @staticmethod
    def paint(x):
        return x*2


@pytest.mark.parametrize("arm", ARMS)
def test_teacher_storage_and_causal_lag(arm):
    student = torch.tensor([1.])
    t = Teacher(arm, Scalar(1, 1, bias=False), student, 5)
    student.fill_(3.)
    assert t.net.weight.item() == 1.
    t.follow(student)
    expected = 1. if arm == "Frozen" else 1.0002
    assert t.net.weight.item() == pytest.approx(expected)
    assert not t.net.weight.requires_grad and t.weights.data_ptr() != student.data_ptr()


@pytest.mark.parametrize("arm", ARMS)
def test_renewal_and_release(arm):
    t = Teacher(arm, Scalar(1, 1, bias=False), torch.ones(1), 12)
    for i in range(12):
        t.confirm(i+1, i+1 in (2, 4, 10))
        t.record(i)
    expected = [1.]+[.1]*6+[1.]*2+[.1]*3 if arm == "Reward" else [1.]*12
    torch.testing.assert_close(t.penalties, torch.tensor(expected))


def test_forecast_only_and_teacher_has_no_gradient():
    t = Teacher("Reward", Scalar(1, 1, bias=False), torch.ones(1), 2)
    past = torch.ones(1, 1, 1, requires_grad=True)
    student = torch.tensor([[[3.]]], requires_grad=True)
    t.confirm(1, True)
    loss = t.disagreement(student, Paint.paint(student), past, Paint)
    loss.backward()
    assert loss.item() == pytest.approx(.5)
    assert student.grad.item() == pytest.approx(1.)
    assert t.net.weight.grad is None and past.grad is None
    torch.testing.assert_close(t.current, torch.tensor([1., 4.]))
