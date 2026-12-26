"""Task 00462. Isolate the first divergence between frozen and learning 100k play."""
import argparse
from pathlib import Path

import numpy as np

from eightlong_eval import live_scores
from eightlong_train import PARENT
from folio_eval import archive
from priming_audit import require
from ratecontrol_check import manifest, verified


def different(x, y):
    require(x.shape == y.shape and x.dtype == y.dtype, "Incompatible stream data")
    for i in range(0, len(x), 256):
        a, b = x[i:i+256], y[i:i+256]
        changed = np.flatnonzero((a != b).reshape(len(a), -1).any(1))
        if len(changed):
            return int(changed[0])+i+1
    return None


def compare(out, parent):
    folder = out/"control"
    live_scores(folder, parent)
    files = manifest(parent, PARENT)
    baseline = np.load(verified(parent, files, "play/forecasts.npy"), mmap_mode="r", allow_pickle=False)
    actual = np.load(folder/"play/forecasts.npy", mmap_mode="r", allow_pickle=False)
    np.testing.assert_array_equal(baseline[:8], actual[:8], strict=True)
    result = dict(same_prefix=8, forecast=different(baseline, actual))
    with (np.load(verified(parent, files, "play/stream.npz"), allow_pickle=False) as old,
          np.load(folder/"play/stream.npz", allow_pickle=False) as data):
        for key in old:
            np.testing.assert_array_equal(old[key][:8], data[key][:8], strict=True)
        np.testing.assert_array_equal(old["lights"], data["lights"], strict=True)
        result.update(action=different(old["actions"], data["actions"]),
                      board=different(old["after"], data["after"]))
    archive(folder/"divergence.json", result, False)
    print("Initial eight ticks verified. First difference at one-based tick", result, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--parent", type=Path, required=True)
    compare(**vars(ap.parse_args()))
