from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rollout_report as R


def test_exact_three_point_boundary():
    n = np.array([250, 250, 250, 256])[:, None]
    rate = np.zeros((4, 2, 6))
    rate[:3, :, :3] = 7/250
    rate[:3, :, 3:] = 8/250
    d = R.contrast(rate, rate*0, n)
    assert d["verdict"] == "ahead" and d["omissions"] == ["ahead"]*3+["unresolved"]*3
    assert R.contrast(rate*0, rate, n)["verdict"] == "behind"
    rate[2, 0, 0] = 6/250
    assert R.contrast(rate, rate*0, n)["verdict"] == "unresolved"
    with pytest.raises(AssertionError):
        R.contrast(rate+.0001, rate, n)


def test_pairing_and_early_exits(tmp_path):
    for number in R.ARMS:
        for world in ("discs", "court"):
            roots = R.sources(number, world, tmp_path/"data", tmp_path/"out")
            for pair in R.CONTRASTS[number]:
                assert set(pair.split(":")) <= roots.keys()
            for arm in roots:
                source, module, passes, cfg = R.settings(arm)
                assert source in roots and (module, cfg) == (R.settings(source)[1], R.settings(source)[3])
                assert passes == (4 if arm in ("Quad", "MaskQuad") else 1)
                if arm in ("Parallel", "Guide"):
                    assert cfg["window"]-cfg["block"] == 24
                elif arm in ("RecentOnly", "Pooled"):
                    assert cfg["window"]-cfg["block"] == 64


@pytest.mark.parametrize("world", ["court", "discs"])
def test_three_paired_horizons_on_late_saves(world):
    shape = (4, 2, 12, 5)
    data = {a:{k:np.zeros(shape) for k in ("food", "centre", "ball")} for a in R.ARMS[180]}
    for d in data.values():
        d["n"] = np.full(shape, 256)
    key = "ball" if world=="court" else "food"
    data["Eight"][key][..., :6, :] = 1.
    data["Mask"][key][..., -6:, 2] = .125
    decisions = R.comparisons(180, world, data)
    assert decisions[f"Mask minus Eight {key} +32"]["verdict"] == "ahead"
    assert decisions[f"Mask minus Eight {key} +16"]["verdict"] == "unresolved"
