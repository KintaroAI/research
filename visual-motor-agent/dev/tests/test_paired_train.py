import numpy as np
import torch

from paired_train import objective, valid_targets


def test_two_windows_stop_before_random_command_but_supervise_its_result():
    explore = np.zeros(21, bool)
    hit = explore.copy()
    explore[13] = True
    hit[15] = True
    ok = valid_targets(explore, hit)
    # Commands and results are indexed as 2*p and 2*p+1.
    assert ok.shape == (5, 2, 8)
    assert ok.sum(-1).tolist() == [[2, 1], [0, 4], [3, 2], [1, 0], [8, 8]]
    for j, row in enumerate(ok):
        for phase in range(2):
            first = (12+j)*2+phase
            assert row[phase].tolist() == [not any(first <= t <= first+k for t in [26, 31]) for k in range(8)]


def test_masked_pixels_and_incomplete_latents_cannot_change_the_gradient():
    class Codec:
        def codes(self, x):
            return x.float().reshape(2, 2, 4, 1, 1).mean(2, keepdim=True)

        def paint(self, z):
            return z.repeat_interleave(4, 1).squeeze(2)

    mask = torch.arange(8)[None] < torch.tensor([[0], [5]])
    x = torch.zeros(2, 8, 1, 1, dtype=torch.uint8)
    def evaluate():
        z = torch.full((2, 2, 1, 1, 1), .5, requires_grad=True)
        code, pixel = objective(z, x, mask, Codec())
        (code+pixel).backward()
        return z.grad
    a = evaluate()
    x[~mask] = 155
    b = evaluate()
    assert torch.equal(a, b) and torch.equal(a[0], torch.zeros_like(a[0]))
    assert a[1].abs().min() > 0
    x[1, 0] = 255
    assert not torch.equal(b, evaluate())
