"""Task 00454 follow-up. Split board accuracy by presence of a command on paired layouts."""
import argparse
from pathlib import Path

import numpy as np

from folio_eval import archive
from priming_audit import require
from visionloop_scores import history


def split(exact_frames, lit):
    require(exact_frames.shape == (1000, len(lit)) and lit.any() and (~lit).any(), "Missing group")
    good = exact_frames == 4
    return {name: history(good[:, mask]) for name, mask in (("unlit", ~lit), ("lit", lit))}


def run(out):
    with np.load(out/"samples.npz", allow_pickle=False) as data:
        lit = data["actions"] != b"?"
        require(lit.sum() == 792 == (~lit).sum(), "Unexpected groups")
        for key in ("starts", "counts"):
            np.testing.assert_array_equal(data[key][lit], data[key][~lit], strict=True)
        clean = data["target"]
        np.testing.assert_array_equal(clean[lit, :, 16:], clean[~lit, :, 16:], strict=True)
    results = {}
    for name in ("Prior", "Once"):
        results[name] = {}
        for sigma in (0, 25):
            with np.load(out/f"trace_{name}_{sigma}.npz", allow_pickle=False) as trace:
                row = split(trace["exact_frames"], lit)
            results[name][str(sigma)] = row
            print(name, sigma, row)
    archive(out/"lighting.json", results, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(**vars(parser.parse_args()))
