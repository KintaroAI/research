"""Exercise a complete miniature paired update on CPU, including teacher timing."""
import numpy as np
import torch

from mazementor import Student
from mazementor_scores import difference, rms


class ToyVision:
    def codes(self, frames):
        return frames.float().reshape(2, -1, 4, 64, 64).mean(2, keepdim=True)/255.

    def paint(self, codes):
        return codes.repeat_interleave(4, dim=1).squeeze(2)


class ToyNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.zeros(1))

    def ahead_block(self, history):
        return self.value.expand_as(history[:, -2:])


def test_transfer_takes_place_after_student_update_and_uses_no_teacher_gradient():
    model = Student(ToyVision(), ToyNet(), torch.tensor([0.]))
    assert model.net.value.requires_grad and not model.teacher.net.value.requires_grad
    assert model.teacher.net.value.data_ptr() != model.net.value.data_ptr()
    assert model.teacher.rate == .0001 and model.opt.lr == .00003
    assert model.teacher.penalty.item() == np.float32(.571546)
    film = torch.zeros_like(model.batch)
    film[24:] = 255
    valid = torch.ones_like(model.valid)
    for i in range(2):
        old = model.teacher.weights.clone()
        gap = (old-model.opt.weights).square().item()
        terms = model.pair(film, valid)
        assert (terms[:2] > 0).all()
        torch.testing.assert_close(terms[2:], torch.full((2,), gap), atol=1e-11, rtol=.01)
        assert model.opt.weights.item() > 0 and model.opt.steps.item() == i+1
        expected = torch.lerp(old, model.opt.weights, .0001)
        assert torch.equal(model.teacher.net.value, expected) and expected.item() > old.item()
        assert model.teacher.net.value.grad is None


def test_teacher_can_change_student_gradient_without_a_real_label():
    model = Student(ToyVision(), ToyNet(), torch.tensor([.5]))
    model.teacher.weights.zero_()
    terms = model.pair(torch.zeros_like(model.batch), torch.zeros_like(model.valid))
    torch.testing.assert_close(terms, torch.tensor([0., 0., .25, .25]))
    torch.testing.assert_close(model.opt.m, torch.tensor([.1*2*.571546]))
    assert model.opt.weights.item() < .5


def test_weight_and_policy_change_are_different_metrics():
    a = np.array([2, 0])
    b = np.array([2, 1])
    assert difference(a, a) is None and difference(a, b) == 2
    assert rms(a, a) == 0 and rms(a, b) == np.sqrt(.5)
