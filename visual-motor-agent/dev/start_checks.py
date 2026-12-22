"""Check the bank on CPU, the state used by each fork and the movie alignment."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from loop_cache import TEST_ROWS
from loop_eval import examples
from loop_model import Loop, TIMES
from priming_audit import require
from reserve_checks import detected
from reset_model import opening
from start_bank import build
from start_eval import SHOW
import shared_vision


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def check_bank(out, source, cache, previous, vision):
    saved = load(out/"Run/bank.pt")
    net = Loop("Budget", "cpu")
    net.load_state_dict(load(source/"Run/Budget.pt")["model"])
    codec = shared_vision.load("cpu", folder=vision)
    data = load(cache/"train_N.pt")
    order = torch.randperm(24000, generator=torch.Generator().manual_seed(282))
    sample = {k:data[k][order[:4]] for k in ("z", "length")}
    bank = build(net, codec, sample)
    for k in ("sources","opening_sha256","selected"):
        require(bank[k] == saved[k], "Bank selection or membership changed")
    for k in ("counts","query"):
        require(torch.equal(bank[k],saved[k]), "Different query or group size")
    # Re-encoding on CPU and CUDA can differ slightly. The selected index
    # above must agree exactly, as must all copied values below.
    for k in ("states","signatures","distances"):
        err = float((bank[k]-saved[k]).abs().max())
        print(k, "max CPU difference", err)
        torch.testing.assert_close(bank[k],saved[k], atol=.002, rtol=0)
    d = (saved["signatures"]-saved["query"]).square().mean(1).sqrt()
    require(torch.equal(d, saved["distances"]), "Distance mismatch")
    i = int(d.argmin())
    selected = saved["states"][i]
    require(i == saved["selected"], "Incorrect bank entry")
    for t in TIMES:
        current = load(out/f"Run/Retrieved/Reserve_{t}.pt")
        require(torch.equal(selected, current["start"]), "Retrieved state changed")
    print("Entries", len(d), "selected", i, "count", int(saved["counts"][i]),
          "frequency winner", int(saved["counts"].argmax()), "nearest distances",
          d.sort().values[:2].tolist(), "exact familiar state",
          torch.equal(selected,load(previous/"Run/donor.pt")))
    base = json.loads((previous/"probe.json").read_text())["Reset"]
    current = json.loads((out/"probe.json").read_text())["Familiar"]
    require(all(base[k] == current[k] for k in base), "Familiar probes changed")


def check_selector(out, previous, cache):
    key, prior = [load(d/"Run/key.pt") for d in (out,previous)]
    require(set(key) == set(prior), "Unexpected selector entries")
    for k in key:
        require(torch.equal(key[k], prior[k]) if k == "code" else prior[k] == key[k],
                "Recruitment changed")
    stats = json.loads((out/"selector.json").read_text())
    for name in ("train_N", *("test_"+k for k in TEST_ROWS)):
        data = load(cache/(name+".pt"))
        hit = opening(key, data["z"], data["length"])
        require(torch.equal(hit, detected(data, key)), "Late or missing match")
        require(bool(hit.all()) if name.endswith("_N") else not hit.any(), "Opening error")
        if name.startswith("test_"):
            late = int(detected(data, key, remove=1).sum())
            require(stats[name[5:]] == dict(n=len(hit), detected=int(hit.sum()), without_first=late),
                    "Incorrect selector statistics")
    print("All opening decisions verified")


def check_video(out):
    with np.load(out/"visual.npz") as visual:
        history, future = examples()
        np.testing.assert_array_equal(history, visual["history"])
        np.testing.assert_array_equal(future, visual["future"])
        pred = visual["prediction"]
    for i,name in enumerate(SHOW):
        with np.load(out/"pages"/(name+".npz")) as pages:
            scored = np.concatenate([pages[k][512:514] for k in ("R","N")])
        np.testing.assert_array_equal(pred[i,:,6], scored)
    print("Verified all 24 displayed +7 forecasts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","source","previous","cache","vision"):
        p.add_argument("--"+k, type=Path, required=True)
    args = p.parse_args()
    check_bank(**vars(args))
    check_selector(args.out, args.previous, args.cache)
    check_video(args.out)
