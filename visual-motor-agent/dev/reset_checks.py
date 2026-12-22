"""Reproduce the donor from an opening alone and check causal routing on CPU."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from loop_cache import TEST_ROWS
from loop_eval import examples
from loop_model import Loop
from priming_audit import require
from priming_cache import spatial
from reserve_checks import detected
from reset_eval import SHOW
from reset_model import opening
from shift_data import render
import shared_vision


def subset(original, current):
    """The Base probe adds measurements to vm-00267's exact statistics."""
    if isinstance(original, dict):
        for k, v in original.items():
            subset(v, current[k])
    else:
        require(original == current, "Base probe mismatch")


@torch.inference_mode()
def check(out, source, previous, cache, vision):
    def load(path):
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)

    donor = load(out/"Run/donor.pt")
    net = Loop("Budget", "cpu")
    net.load_state_dict(load(source/"Run/Budget.pt")["model"])
    # Independently construct the familiar clip without generating a cue or
    # future. Allow small CPU vs GPU codec differences in the post-marker code.
    codec = shared_vision.load("cpu", folder=vision)
    e = render(np.full((1, 4, 16), 4, dtype=np.uint8))
    z = spatial(codec.codes(torch.from_numpy(e)))
    expected = net.remember(z, torch.ones(1, dtype=torch.long), off=True)[0][0]
    torch.testing.assert_close(donor, expected, rtol=0, atol=1.e-3)
    print("Max absolute CPU donor difference", float((donor-expected).abs().max()))
    key = load(out/"Run/key.pt")
    prior = load(previous/"Run/key.pt")
    require(set(key) == set(prior), "Unexpected selector fields")
    for k in key:
        require(torch.equal(key[k], prior[k]) if k == "code" else key[k] == prior[k],
                "Changed recruitment")
    stats = json.loads((out/"selector.json").read_text())
    for name in ["train_N", *("test_"+k for k in TEST_ROWS)]:
        data = load(cache/(name+".pt"))
        hit = opening(key, data["z"], data["length"])
        require(torch.equal(hit, detected(data, key)), "Late or missing match")
        require(bool(hit.all()) if name.endswith("_N") else not hit.any(), "Opening error")
        late = int(detected(data, key, remove=1).sum())
        if name.startswith("test_"):
            require(stats[name[5:]] == dict(n=len(hit), detected=int(hit.sum()), without_first=late),
                    "Incorrect opening statistics")
        print(name, "first clip", int(hit.sum()), "any later match", late)
    probe = json.loads((out/"probe.json").read_text())
    subset(json.loads((previous/"probe.json").read_text()), probe["Base"])
    with np.load(out/"visual.npz") as visual:
        history, future = examples()
        np.testing.assert_array_equal(history, visual["history"])
        np.testing.assert_array_equal(future, visual["future"])
        pred = visual["prediction"]
    for i,name in enumerate(SHOW):
        with np.load(out/"pages"/(name+".npz")) as pages:
            scored = np.concatenate([pages[k][512:514] for k in ("R","N")])
        np.testing.assert_array_equal(pred[i,:,6], scored)
    print("Baseline probes and 24 displayed +7 predictions match")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","source","previous","cache","vision"):
        p.add_argument("--"+k, type=Path, required=True)
    check(**vars(p.parse_args()))
