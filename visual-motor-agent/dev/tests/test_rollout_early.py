"""Supplementary 40k brightness and food checks without loading a model."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
import rollout_early as R


def test_extra_counts_bright_area_and_selects_only_food(tmp_path):
    root = tmp_path / "discs"
    args = SimpleNamespace(out=tmp_path / "early")
    saved = args.out / "sanity/discs/work"
    source = root / "exams/work"
    for folder in (saved, source):
        folder.mkdir(parents=True)
    stem = "QuadFirst_s2_40000.npz"
    frames = np.full((2, 110, 2, 2), 21, np.uint8)
    frames[0, 35] = 94
    frames[1, 105, 0] = 94
    exam = SimpleNamespace(frames=frames, cfg=SimpleNamespace(bg=21, grey=94))
    images = np.full((2, 2, 2, 2), 57, np.uint8)
    images[:, 1] = 58
    np.savez(saved / stem, e=[0, 1], s=[3, 5], ticks=[32, 100], images=images)
    found = np.zeros((3, 2, 5), bool)
    found[0, 1, 2] = True
    found[1] = True  # Poison does not contribute.
    found[2, :, 4] = True
    np.savez(source / stem, kinds=["food", "poison", "food"], found=found)
    rows = [{}, {}]
    R.extra(rows, args, root, "QuadFirst", "work", exam)
    assert rows == [dict(coverage=0, true_coverage=.5, found=.25),
                    dict(coverage=1, true_coverage=.25, found=.5)]


def test_figure_matches_truth_pass_and_tick(tmp_path):
    from PIL import Image
    folder = tmp_path / "sanity/discs/spare3001"
    folder.mkdir(parents=True)
    frames = np.zeros((1, 1176, 64, 64), np.uint8)
    frames[0, 1107], frames[0, 1175] = 10, 20
    for arm, value in zip(R.ARMS, [80, 160]):
        images = np.zeros((8, 2, 64, 64), np.uint8)
        images[7, 0], images[7, 1] = value, value + 10
        np.savez(folder / f"{arm}_s2_40000.npz", ticks=[32, 100], e=np.zeros(8),
                 s=np.arange(200, 1076, 125), images=images)
    dest = tmp_path / "example.png"
    R.figure(tmp_path, SimpleNamespace(frames=frames), dest)
    with Image.open(dest) as im:
        assert im.width <= 960 and dest.stat().st_size < 200 * 1024
        samples = np.array(im.convert("L"))[244::272, 268::272]
        np.testing.assert_allclose(samples, [[10, 80, 160], [20, 90, 170]], atol=2)
    with pytest.raises(ValueError, match="--check"):
        R.main(tmp_path, image=dest)
