"""Task 00224. Post-review paired changes under branch removal at the final save."""
import argparse
import json
from pathlib import Path

import numpy as np


def score(folder):
    def read(name):
        with np.load(folder / name, allow_pickle=False) as pack:
            eligible, hit = (pack[k][:, 3:6, :, 1] for k in ("eligible", "hit"))
        if eligible.shape != (4, 3, 128, 3) or (hit & ~eligible).any():
            raise ValueError("Expected unseen +16 outcomes for every recording and assignment")
        return eligible, hit

    eligible, full = read("forecast_60000.npz")
    target, ablated = read("ablate.npz")
    np.testing.assert_array_equal(eligible, target)
    counts = eligible.sum((2, 3))
    def rate(mask):
        return float((mask.sum((2, 3)) / counts).mean())
    lost = rate(full & ~ablated)
    gained = rate(ablated & ~full)
    np.testing.assert_allclose(rate(ablated)-rate(full), gained-lost)
    return dict(full=rate(full), ablated=rate(ablated), lost=lost, gained=gained,
                changed=rate(full ^ ablated))


def analyze(out):
    result = {}
    for seed in (1, 2):
        name = f"Coop_s{seed}"
        result[name] = score(out / name)
        print(name, " ".join(f"{key} {value:.4%}" for key, value in result[name].items()))
    (out / "flips.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    analyze(**vars(parser.parse_args()))
