"""Task 00236. Check widths, identical reference initialization and frozen reloads."""
import pytest
import torch
from torch.nn.utils import parameters_to_vector

import width_train as W


@pytest.mark.parametrize("width", W.WIDTHS)
def test_shape_and_reload(width, tmp_path):
    net = W.model(width, "cpu")
    sample = torch.arange(4*64*64, dtype=torch.uint8).view(1, 4, 64, 64)
    z = net.codes(sample)
    assert z.shape == (1, 1, width, 4, 4) and z.element_size()*z.numel() == 64*width
    assert net.paint(z).shape == sample.shape
    assert not hasattr(net, "predictor")
    if width == 64:
        ref = W.P.vision("cpu")
        assert torch.equal(parameters_to_vector(net.parameters()), parameters_to_vector(ref.parameters()))
        folder = tmp_path
    else:
        folder = tmp_path / f"W{width}"
        folder.mkdir()
    torch.save(dict(seed=1, model=net.cfg, cell=16, domains=W.P.DOMAINS, tick=40000,
                    state=net.state_dict()), folder/"vision_40000.pt")
    fresh = W.load(tmp_path, tmp_path, width)
    assert not fresh.training and not any(p.requires_grad for p in fresh.parameters())
    assert torch.equal(fresh.codes(sample), z)


def test_reject_other_width():
    with pytest.raises(ValueError):
        W.model(2, "cpu")
