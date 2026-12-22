"""CPU checks of the learned choice, error breakdown and movie alignment."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from loop_cache import TEST_ROWS
from loop_eval import examples
from loop_model import TIMES
from loop_scores import targets
from priming_audit import read, require
from reserve_media import STEMS
from reserve_model import available, recruit


def detected(data, key, remove=0):
    """Compare valid clips one at a time in double precision."""
    length = data["length"]-remove
    best = torch.full((len(length),), torch.inf, dtype=torch.float64)
    for age, clip in enumerate(data["z"].flip(1).unbind(1)):
        rms = (clip.double()-key["code"].double()).square().mean((-1, -2)).sqrt()
        best = torch.where(age < length, torch.minimum(best, rms), best)
    return (best < key["threshold"]) & key["enabled"]


def verify_choices(out, source, cache):
    def load(path):
        return torch.load(path, weights_only=True, map_location="cpu", mmap=True)

    key = load(out/"Run/key.pt")
    slot, base = available(load(source/"Run/Budget_calibrate_trace.pt"))
    require((slot, base) == (key["slot"], key["baseline"]), "Wrong trigger baseline")
    train = load(cache/"train_N.pt")
    order = torch.randperm(24000, generator=torch.Generator().manual_seed(282))
    sample = order[:4]
    proto = recruit(train["z"][sample], train["length"][sample], key["loss"], base)
    for k,v in proto.items():
        require(torch.equal(v, key[k]) if torch.is_tensor(v) else v == key[k], "Key fit differs")
    hit = detected(train, key)[order]
    require((int(hit.sum()), int(hit[4:].sum())) == (key["selected"], key["subsequent"]),
            "Training support differs")
    stats = json.loads((out/"selector.json").read_text())
    parts = []
    for name in TEST_ROWS:
        data = load(cache/f"test_{name}.pt")
        found = detected(data, key)
        removed = detected(data, key, remove=1)
        require(stats[name] == dict(n=len(found), detected=int(found.sum()),
                                    without_first=int(removed.sum())), "Wrong selector counts")
        parts.append(found)
    with np.load(out/"routes.npz") as masks:
        for t in TIMES:
            np.testing.assert_array_equal(masks[f"Learned_{t}"], torch.cat(parts).numpy() & (t > 0))
    print("Recomputed key and all training, open and opening-removed matches")


def verify_views(out):
    with np.load(out/"visual.npz") as clips:
        history, future = examples()
        np.testing.assert_array_equal(history, clips["history"])
        np.testing.assert_array_equal(future, clips["future"])
        pred = clips["prediction"]
    for i,name in enumerate(STEMS):
        with np.load(out/"pages"/(name+".npz")) as pages:
            true = np.concatenate([pages[k][512:514] for k in ("R","N")])
        np.testing.assert_array_equal(pred[i,:,6], true)
    print("Matched all displayed inputs, targets and 24 forecasts at +7")
    with np.load(out/"pages/Marker_24000.npz") as pages:
        ids = read(pages["N"])
    truth = targets()["N"]
    ok = ids == truth
    same = ids[::2] == ids[1::2]
    correct = ok[::2] & ok[1::2]
    reverse = (ids[::2] == truth[1::2]) & (ids[1::2] == truth[::2])
    print("N individual hits", int(ok.sum()), "of", ids.size, "paired correct", int(correct.sum()),
          "reversed", int(reverse.sum()), "same", int(same.sum()),
          "other", int((~(same | correct | reverse)).sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "source", "cache"):
        p.add_argument("--"+k, type=Path, required=True)
    args = p.parse_args()
    verify_choices(args.out, args.source, args.cache)
    verify_views(args.out)
