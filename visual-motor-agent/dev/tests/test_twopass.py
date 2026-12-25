"""Task 00457. Check both paths into the shared weights and the real 8-bit input."""
import pytest
import torch

import boardvision
import twopass
import twopass_eval


def test_rounding_matches_pixels_and_has_gradient():
    x = torch.tensor([-1., 0., 0.5, 1.5, 64.1, 127.5, 139.6, 254., 255., 300.], requires_grad=True)
    y = twopass.feedback(x/255)
    torch.testing.assert_close(y, x.detach().round().clamp(0, 255), rtol=0, atol=0)
    y.sum().backward()
    torch.testing.assert_close(x.grad[2:-2], torch.ones(6))
    assert x.grad[0] == x.grad[-1] == 0


class SharedScale:
    def __init__(self):
        self.scale = torch.tensor(.8, dtype=torch.float64, requires_grad=True)
        self.seen = []

    def codes(self, levels):
        self.seen.append(levels.detach().clone())
        return levels.double()/255

    def paint(self, codes):
        return self.scale*codes


def test_clean_supervision_and_second_gradient_reaches_first_call():
    model = SharedScale()
    noisy = torch.full((1, 4, 2, 2), 144, dtype=torch.uint8)
    clean = torch.full_like(noisy, 123)
    costs = twopass.terms(model, noisy, clean)
    assert costs.shape == (2,) and len(model.seen) == 2
    assert torch.equal(model.seen[0], noisy)
    # 144 × .8 = 115.2. The system receives 115 and trains it toward 123.
    assert torch.all(model.seen[1] == 115)
    target = clean.float()/255
    expected = torch.stack([boardvision.loss(model.scale*torch.full_like(target.double(), x/255), target)
                            for x in (144, 115)])
    torch.testing.assert_close(costs, expected)
    costs.mean().backward()
    # The second prediction has a direct derivative 115/255 and a second
    # contribution .8*144/255 through the first reconstruction.
    y = target[0, 0, 0, 0].item()
    derivative = (1+8*y)*((.8*144/255-y)*144/255 + (.8*115/255-y)*(115+.8*144)/255)
    assert model.scale.grad.item() == pytest.approx(derivative)


def test_checkpoint_requires_twice_metadata(tmp_path):
    with pytest.raises(ValueError, match="Unknown"):
        twopass_eval.load(tmp_path, tick=4)
    (tmp_path/"Twice").mkdir()
    torch.save(dict(state={}, arm="Once"), tmp_path/"Twice/vision_40000.pt")
    with pytest.raises(ValueError, match="Unexpected"):
        twopass_eval.load(tmp_path)
