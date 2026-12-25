"""Task 00454. Variable training count, rendering, noise and frozen feedback readout."""
import numpy as np
import pytest
import torch

import manyblocks as mb
from manyblocks_eval import ManyReadout, load
from visionloop import COUNTS


def test_draws_exclude_held_pairs_and_reserved_blocks():
    data = mb.schedule(12)
    assert set(data["counts"].flat) == set(range(11))
    assert set(data["sigma"].flat) == set(range(26))
    assert (data["commands"][:, :24] == -1).all()
    assert set(data["commands"][:, 24:].flat) == set(range(5))
    held = set(map(tuple, mb.play.trials()[:180, :2]))
    rows = data["starts"].reshape(-1, 12)
    assert (rows[:, 0] == rows[:, 1]).sum() == 12*8
    for (c, g, *blocks), k in zip(rows, data["counts"].flat, strict=True):
        assert (c, g) not in held
        assert c != g or c not in mb.OVERLAP
        assert len(set(blocks[:k])) == k and blocks[k:] == [-1]*(10-k)
        assert all(0 <= b < 36 and b not in (c, g) for b in blocks[:k])
        assert k != 1 or blocks[0] not in mb.world.reserved(g)


def test_training_matches_game_pixels_and_clean_targets(monkeypatch):
    monkeypatch.setattr(mb, "LIGHTS", 32)
    plan = mb.schedule(1)
    plan["sigma"][0, :2] = [0, 25]
    stream = mb.Stream(plan, "cpu")
    x, target = stream.batch(0, "Denoise", torch.Generator().manual_seed(5))
    lights = mb.squares.lights(32, 45402)
    assert torch.equal(x[0], target[0]) and not torch.equal(x[1], target[1])
    assert not torch.equal(x[1, 0], x[1, 1])
    for j, (c, g, *blocks) in enumerate(plan["starts"][0]):
        cmd = plan["commands"][0, j]
        action = "?" if cmd == -1 else "UDLRC"[cmd]
        truth = mb.squares.signal(c, g, action, lights[plan["lights"][0, j]])
        for b in blocks[:plan["counts"][0, j]]:
            mb.world.paint(truth, b)
        np.testing.assert_array_equal(truth, target[j].numpy(), strict=True)


def test_nested_probes_and_feedback_detect_one_missing_block():
    layouts = mb.probe_layouts().reshape(11, 72, 12)
    for k, rows in enumerate(layouts):
        np.testing.assert_array_equal(rows[:, :2+k], layouts[-1, :, :2+k])
        assert (rows[:, 2+k:] == -1).all()
    starts = layouts[[0, 1, 10, 10], [0, 1, 2, 70]]
    target = torch.from_numpy(np.stack([mb.render(row) for row in starts]))[:, None].repeat(1, 4, 1, 1)
    reader = ManyReadout(target, torch.from_numpy(starts), torch.full((4,), -1))
    images = target.clone()
    images[2, 0] = torch.from_numpy(mb.render(layouts[9, 2]))
    images[0, 3] = torch.from_numpy(mb.render(layouts[1, 0]))
    result = reader.measure(images, target, target)
    for name in ("exact_frames", "block_frames"):
        assert result[:, COUNTS.index(name)].tolist() == [3, 4, 3, 4]
    for name in ("goal_frames", "cursor_frames"):
        assert result[:, COUNTS.index(name)].tolist() == [4]*4


def test_checkpoint_origin(tmp_path):
    (tmp_path/"Once").mkdir()
    torch.save(dict(state={}, source="wrong"), tmp_path/"Once/vision_40000.pt")
    with pytest.raises(ValueError, match="Incompatible"):
        load(tmp_path)
    with pytest.raises(ValueError, match="Unknown"):
        load(tmp_path, "Prior")
