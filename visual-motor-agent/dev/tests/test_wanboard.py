from types import SimpleNamespace
import numpy as np
import pytest
import torch

from eight import frame
import square_world
import wanboard as w
import wanboard_scores as scores


def test_wan_anchor_and_normalization():
    start = torch.full((2, 64, 64), 253, dtype=torch.uint8)
    clips = torch.arange(32, dtype=torch.uint8).view(1, -1, 1, 1).expand(2, 32, 64, 64)
    rgb = w.video(start, clips)
    assert rgb.shape == (2, 3, 33, 64, 64) and rgb.min() == -1
    assert torch.equal(w.grayscale(rgb), clips)
    with pytest.raises(ValueError):
        w.grayscale(rgb[:, :, :-1])
    with pytest.raises(ValueError):
        w.video(start, clips[:, :-1])


def test_mode_and_axis_order():
    x = torch.zeros(1, 3, 5, 64, 64)
    z = torch.zeros(1, 16, 2, 8, 8)
    model = SimpleNamespace(encode=lambda v: SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: z)),
                            decode=lambda v: SimpleNamespace(sample=x))
    y, codes, _ = w.forward("Wan", model, x)
    assert codes is z and y.shape == (1, 4, 64, 64) and y.min() == 128
    with pytest.raises(ValueError):
        w.forward("Wan", model, torch.zeros(1, 3, 9, 64, 64))


def test_dark_anchor():
    starts = np.array([[0, 3, 4, 8, -1], [0, 0, -1, -1, -1]])
    a = w.anchor(starts)
    assert a[0, 17, 41] == a[0, 25, 25] == 122
    np.testing.assert_array_equal(a[1], square_world.draw(0, 0))
    assert (a[:, 4:12, 8:16] == 48).all()


def test_strict_threshold_ties_and_temporal_split():
    lights = square_world.lights(24, 77)[:, 0]
    acts = np.zeros((2, 12), np.int8)
    acts[0, 4] = 4
    acts[1, 3] = 4
    x = np.array([frame((i, 14, 35), int(k), lights[i])
                  for i, k in enumerate(acts.flatten())]).reshape(2, 12, 64, 64)
    pred = x.copy()
    pred[0, 0, 17:24, 9:16] = 37
    pred[0, 5, 4:12, 8:16] = 114
    pred[1, 4, 4:12, 18:26] = pred[1, 4, 4:12, 8:16]
    result = scores.score(pred, x, acts)
    assert result["all"]["board"] == 23 and result["tail"]["board"] == 16
    assert result["refresh"]["winner"] == 8 and result["refresh"]["command"] == 7
    assert result["stable"]["winner"] == 7 and result["stable"]["clips"] == 1
    assert result["tail"]["all_joint"] == 0
    assert scores.score(x, x, acts)["all"]["all_joint"] == 2
