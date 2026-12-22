"""Task 00291. Decode the two pre-feedback candidates and certify common training credit."""
import argparse
from pathlib import Path

import numpy as np

from hidden_model import revise
from priming_audit import load, require
from priming_scores import _read
from stream_live import save
import stream_scores


def credit(match, frozen, spare, threshold, assigned):
    """If both possible routes give the same credit, all future updates are shared.

    Recruitment on unmatched examples is the original frozen scan, independent of
    the active branch. Matched examples enter the same four-example queues in order.
    """
    require(np.isfinite(threshold) and np.isfinite(frozen).all() and np.isfinite(spare).all(),
            "Invalid evidence")
    for i in np.flatnonzero(match >= 0):
        slot = int(match[i])
        for current in (-1, slot):
            actual = revise(slot,current,float(frozen[i]),float(spare[i]),threshold)
            require(actual.learn == assigned[i], f"Path-dependent training credit at {i}")


def live_inputs(out, cache):
    folder = out/"Run/Four"
    ctl = load(folder,"controller")
    default = load(cache,"default")
    live = {k:ctl[k].numpy() for k in ("match","event","learnslot","spare")}
    live.update(threshold=ctl["threshold"],frozen=default["loss"].numpy())
    credit(live["match"],live["frozen"],live["spare"],live["threshold"],live["learnslot"])
    print("Both choices reproduce credit on",np.count_nonzero(live["match"] >= 0),"matches")
    base = default["prediction"].numpy()
    spare = load(folder,"candidates").numpy()
    chosen = load(folder,"live").numpy()
    route = ctl["route"].numpy()
    for start in range(0,len(base),512):
        s = slice(start,start+512)
        require(np.array_equal(chosen[s],np.where(route[s,None,None] >= 0,spare[s],base[s])),
                "Incorrect recorded forecast")
    require((load(cache,"views")["opening"][:,-2:] == 22).all(), "Strip would cover content")
    live["duration"] = load(cache,"stream")["length"].numpy().astype(np.int64)*4+8
    truth = _read(load(cache,"truth").numpy())
    live["hits"] = np.stack([_read(x) == truth for x in (base,spare)])
    save(out/"live_inputs.npz", live)


def open_inputs(out, cache):
    with np.load(out/"evidence.npz") as e:
        test = dict(match=e["match_Four_63000"],frozen=e["default"],spare=e["Four_63000"],
                    frozen_bursts=e["defaultNoisy"],spare_bursts=e["FourNoisy_63000"])
    require(all(np.isfinite(x).all() for x in test.values()),"Invalid held-out evidence")
    require((test["match"][:3328] == -1).all(),"Familiar opening matched a new path")
    pages = out/"pages"
    truth = stream_scores.targets()
    with np.load(pages/"frozen.npz") as base, np.load(pages/"spare_Four_63000.npz") as spare:
        for key in ("A","D","O","Discs"):
            np.testing.assert_array_equal(base[key],spare[key],strict=True)
        test["hits"] = np.stack([np.concatenate([_read(x[k]) == truth[k] for k in "RNS"])
                                 for x in (base,spare)])
    # Durations used only on R/N. Keep the same stored row indices as the losses.
    test["duration"] = np.zeros(len(test["match"]),np.int64)
    test["duration"][3328:] = np.concatenate([
        4*load(cache,"test_"+k)["length"].numpy().astype(np.int64)+8 for k in "RNS"])
    save(out/"open_inputs.npz", test)
    print("Scored both candidates at +7 and checked 3,328 familiar histories")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out","cache"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    live_inputs(args.out,args.cache)
    open_inputs(args.out,args.cache)
