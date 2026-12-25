"""Check the actual unrolled derivatives, clean targets and second-pass inputs."""
import numpy as np
import pytest
import torch

from passdepth import corrupt, scales, terms
from twopass import terms as original
from twopass_eval import load_checkpoint


class Gain:
    def __init__(self):
        self.gain = torch.tensor(.8, dtype=torch.float64, requires_grad=True)
        self.seen = []

    def codes(self, x):
        self.seen.append(x.detach().clone())
        return x.double()/255

    def paint(self, code):
        return code*self.gain


@pytest.mark.parametrize("passes,delta", [(10, None), (2, 3.4)])
def test_shared_gradient_matches_unrolled_derivative(passes, delta):
    student = Gain()
    x = torch.full((1, 4, 3, 3), 144, dtype=torch.uint8)
    target = torch.full_like(x, 122)
    noise = None if delta is None else torch.full_like(x, delta, dtype=torch.float64)
    costs = terms(student, x, target, passes, noise)
    assert len(costs) == len(student.seen) == passes
    costs.mean().backward()
    # Uniform frames make the signed spatial error zero. Each stage inherits
    # the derivative of the previous prediction through rounding.
    level, derivative, total = 144, 0., 0.
    y = (target.float()/255)[0, 0, 0, 0].item()
    for i, frame in enumerate(student.seen):
        assert (frame == level).all()
        derivative = level/255 + .8*derivative
        diff = .8*level/255-y
        assert costs[i].item() == pytest.approx((1+8*y)*diff**2)
        total += 2*(1+8*y)*diff*derivative/passes
        level = round(.8*level)
        if i == 0 and delta is not None:
            level = round(level+delta)
    assert student.gain.grad.item() == pytest.approx(total)


def test_second_noise_applies_after_quantization_and_saturates():
    pixels = torch.tensor([1., 120., 240., 10.], requires_grad=True)
    fed = corrupt(pixels, torch.tensor([-4., .6, 18., -.3]))
    torch.testing.assert_close(fed, torch.tensor([0., 121., 255., 10.]))
    fed.sum().backward()
    torch.testing.assert_close(pixels.grad, torch.tensor([0., 1., 0., 1.]))


def test_zero_second_noise_preserves_two_pass_loss_and_gradient():
    x = torch.arange(64, 128, dtype=torch.uint8).reshape(1, 4, 4, 4)
    target = x.flip(-1)
    before, after = Gain(), Gain()
    a = original(before, x, target)
    audit = torch.empty_like(x), torch.empty_like(x)
    b = terms(after, x, target, 2, torch.zeros_like(x).float(), audit)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert torch.equal(audit[0], audit[1]) and torch.equal(audit[0], before.seen[1])
    a.mean().backward()
    b.mean().backward()
    torch.testing.assert_close(before.gain.grad, after.gain.grad, rtol=0, atol=0)


def test_repeatable_noise_schedule_has_full_support():
    s = scales()
    assert s.shape == (40000, 48) and s.dtype == np.uint8
    np.testing.assert_array_equal(s, scales())
    np.testing.assert_array_equal(np.unique(s), np.arange(26))


def test_loader_rejects_wrong_training_arm(tmp_path):
    torch.save(dict(arm="Noisy", state={}), tmp_path/"vision_40000.pt")
    with pytest.raises(ValueError, match="Unexpected"):
        load_checkpoint(tmp_path, "Ten", 40000, "cpu")
