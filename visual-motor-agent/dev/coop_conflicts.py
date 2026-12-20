"""Task 00224. Exploratory test for incompatible choices on a tile shared by two objects.

If A has pixels in B's center tile, giving all of A's tiles one pair forces
a match at B's center. Measure these cases on the same near pairs used in
coop_tracking. Ground truth enters this diagnostic only.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import coop_tracking as K
import motion_tracking as T


def conflicts(xy, tile):
    """Each input is a fully visible square whenever the pair is eligible."""
    a, b = np.triu_indices(3, 1)
    def touches(i, j):
        corner = 16*np.stack((tile[..., j] % 4, tile[..., j]//4), axis=-1)
        center = xy[..., i, :]
        return ((center+T.W.HALF >= corner) & (center-T.W.HALF <= corner+15)).all(-1)
    return touches(a, b) | touches(b, a)


def analyze(out, motion):
    idx = T.index()
    geometry, components = K.inputs(idx)
    masks = []
    for rec, seed in enumerate(T.RECORDINGS):
        exam = T.W.exam(seed, 3)
        e, t = exam.regular()
        at = (e[:, None], t[:, None]+np.arange(-20, 1, 4))
        masks.append(conflicts(exam.xy[at], idx.tile[rec]))
    near = geometry.masks["near_pair"]
    mixed = np.stack(masks) & near
    separate = near & ~mixed
    linked = np.take_along_axis(components.reshape(*components.shape[:-2], 256),
                                geometry.centers[:, None], axis=-1)
    result = dict(counts={k: m.sum((1, 2, 3)).tolist() for k, m in
                          (("near", near), ("mixed", mixed), ("separate", separate))},
                  conflict=T.rate(mixed[:, None], near))
    ref = json.loads((out / "cooperation.json").read_text())
    for name, folder in (("Persist", motion), ("Coop", out)):
        with np.load(folder / f"{name}_s1" / "forecast_60000.npz", allow_pickle=False) as data:
            same = K.choices(data["paths"])
        same = np.take_along_axis(same.reshape(*same.shape[:-2], 256),
                                  geometry.centers[:, None], axis=-1)
        result[name] = {key: T.rate(same, mask) for key, mask in
                        (("near", near), ("mixed", mixed), ("separate", separate))}
        np.testing.assert_allclose(result[name]["near"], ref["runs"][name+"_s1"]["mean"]["near_pair"])
    result["component"] = {key: T.rate(linked, mask) for key, mask in
                           (("near", near), ("mixed", mixed), ("separate", separate))}
    np.testing.assert_allclose(result["component"]["near"], ref["runs"]["Coop_s1"]["mean"]["near_component"])
    result["mixed_share_of_joins"] = float((linked & mixed[:, None]).sum() / (linked & near[:, None]).sum())
    print("Near pairs with a shared center tile footprint", result)
    (out / "conflicts.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    analyze(**vars(parser.parse_args()))
