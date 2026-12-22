"""Task 00287. Reconstruct feedback, decisions and learning independently on CPU."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import confirm_data
import hidden_checks
import hidden_data
from priming_audit import load, require
from reserve_model import available
import shared_vision
import stream_data
from stream_model import TIMES, scan


def check_stream(cache, mask=None):
    stream_data.disjoint()
    views = load(cache,"views")
    stream = load(cache,"stream")
    truth = load(cache,"truth")
    if mask is None:
        mask = confirm_data.noise()
        require(np.diff(np.flatnonzero(mask)).min() >= 9, "Spacing")
    manifest = json.loads((cache/"manifest.json").read_text())
    require(np.flatnonzero(mask).tolist() == manifest["flips"]["train"], "Mask mismatch")
    require(not mask[:6000].any(), "Corrupted clean prefix")
    dest = np.argsort(stream_data.order())
    offset = 0
    for k,count in stream_data.COUNTS.items():
        total = 0
        for raw in hidden_data.train(k,True):
            ids = dest[offset:offset+len(raw)]
            total += int(mask[ids].sum())
            offset += len(raw)
            for field,j in (("opening",0),("last",-9)):
                require(torch.equal(views[field][ids],torch.from_numpy(raw[:,j])), "Observation changed")
            require(torch.equal(truth[ids],torch.from_numpy(raw[:,-2])), "Incorrect clean truth")
            # Only in the audit, use the same pair's reversed history as an
            # independent source of the alternative answer to the present cue.
            ix = np.arange(len(raw)) ^ mask[ids].astype(np.int64)
            require(torch.equal(stream["pixels"][ids],torch.from_numpy(raw[ix,-8:])), "Wrong feedback")
        require(total == {"R":104,"N":221}.get(k,0), "Reversal count")
    require(offset == len(mask), "Wrong length")
    print("Matched every opening, last observation, true +7 answer and observed target movie")


def replay(indices, match, frozen, spare, threshold, need, start, wins, event=None):
    """Sequential reference using two competing errors per encountered key."""
    active, pending = dict(start),dict(wins)
    route = np.full(len(match),-1,np.int8)
    learn, after = route.copy(),route.copy()
    probe = np.zeros(len(match),bool)
    streak = np.zeros_like(route)
    for i in indices:
        s = int(match[i])
        if s == -1:
            if event is not None and event[i] != -1:
                k = int(event[i])
                require(k not in active and i >= 3,"Invalid recruitment")
                active[k],pending[k] = k,0
                after[i],learn[i-3:i+1] = k,k
            continue
        route[i] = current = active[s]
        errors = {-1:frozen[i],s:spare[i]}
        probe[i] = errors[current] > threshold
        alt = s if current < 0 else -1
        win = probe[i] and errors[alt] < errors[current]
        pending[s] = pending[s]+1 if win else 0
        if pending[s] >= need:
            active[s],pending[s] = alt,0
        # Learning depends on the immediate comparison, never the vote count.
        if not probe[i]:
            learn[i] = current
        elif errors[-1] > threshold or errors[s] < errors[-1]:
            learn[i] = s
        after[i],streak[i] = active[s],pending[s]
    return dict(route=route,learnslot=learn,after=after,probe=probe,streak=streak)


def chronology(folder, cache, source, need):
    ctl = load(folder,"controller")
    stream, default = load(cache,"stream"),load(cache,"default")
    trace = load(source/"Run","Budget_calibrate_trace")
    _, base = available(trace)
    require(ctl["threshold"] == 4*base,"Wrong threshold")
    idle = (~trace[-1024:,6:10].bool().any(0)).nonzero().flatten().tolist()
    found = scan(stream["z"],stream["length"],default["loss"],base,idle)
    require(torch.equal(ctl["match"],found["route"]) and
            torch.equal(ctl["event"],found["event"]),"Discovery changed")
    expected = replay(range(len(ctl["route"])),ctl["match"].tolist(),default["loss"].tolist(),
                      ctl["spare"].tolist(),ctl["threshold"],need,{},{},ctl["event"].tolist())
    for k,value in expected.items():
        np.testing.assert_array_equal(ctl[k].numpy(),value)
    use = ctl["route"] == -1
    require(torch.equal(torch.where(use,default["loss"],ctl["spare"]),ctl["loss"]),"Wrong active error")
    require(torch.equal(load(folder,"live")[use],default["prediction"][use]),"Changed default image")
    print(folder.name, "matched all choices, comparisons, assignments and streaks")
    return ctl


def same(a,b):
    if isinstance(a,dict):
        return set(a) == set(b) and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        return len(a) == len(b) and all(same(x,y) for x,y in zip(a,b,strict=True))
    return torch.equal(a,b) if isinstance(a,torch.Tensor) else a == b


def compare_runs(out,previous):
    one,two = [out/"Run"/k for k in confirm_data.ARMS]
    prior = previous/"Run/Hidden"
    for name in ("live","controller"):
        old,new = load(prior,name),load(one,name)
        if name == "live":
            require(torch.equal(old[:6000],new[:6000]),"Clean prefix prediction change")
        else:
            for k,x in old.items():
                if torch.is_tensor(x):
                    require(torch.equal(x[:6000],new[k][:6000]),"Clean prefix change "+k)
    for t in TIMES:
        a,b = load(one,str(t)),load(two,str(t))
        if t <= 6000:
            before = load(prior,str(t))
            require(all(same(a[k],v) for k,v in before.items()),"One clean prefix mismatch")
        print("Policy checkpoints",t,"tensors equal",
              {k:same(a[k],b[k]) for k in ("model","adam","states","pending")})
    a,b = [load(f,"controller")["learnslot"] for f in (one,two)]
    print("Different learning assignments", int((a != b).sum()))


def check_evidence(evidence, clean, noisy, mask=None):
    a,b = evidence[clean],evidence[noisy]
    if mask is None:
        mask = confirm_data.test_noise()
    require(np.isfinite(a).all() and np.isfinite(b).all(),"Nonfinite evaluation cost")
    np.testing.assert_array_equal(a[~mask],b[~mask])
    # Equivalent input and opposite answers in the original open R/N pair.
    selected = np.flatnonzero(mask)
    other = np.where(selected < 4864,selected+1536,selected-1536)
    np.testing.assert_allclose(b[selected],a[other],atol=.0001,rtol=0)


def check(out, source, cache, vision, previous):
    check_stream(cache)
    compare_runs(out,previous)
    codec = shared_vision.load("cpu",folder=vision)
    with np.load(out/"evidence.npz") as evidence, np.load(out/"routes.npz") as paths:
        check_evidence(evidence,"default","defaultNoisy")
        for arm,need in (("One",1),("Two",2)):
            folder = out/"Run"/arm
            ctl = chronology(folder,cache,source,need)
            ids = hidden_checks.weights(folder,ctl,source,previous)
            hidden_checks.next_batches(cache,folder,source,codec,ctl,ids)
            for t in TIMES:
                snap = load(folder,str(t))
                require(set(snap["active"]) == set(snap["streaks"]),"Incorrect key count")
                for slot,wins in snap["streaks"].items():
                    prev = (ctl["match"][:t] == slot).nonzero().flatten()
                    require(wins == (int(ctl["streak"][prev[-1]]) if len(prev) else 0),
                            "Invalid pending confirmation")
                check_evidence(evidence,f"{arm}_{t}",f"{arm}Noisy_{t}")
                matched = evidence[f"match_{arm}_{t}"]
                for variant in ("","Noisy"):
                    name = f"{arm}{variant}_{t}"
                    result = replay(hidden_data.order(),matched,evidence["default"+variant],
                                    evidence[name],ctl["threshold"],need,
                                    snap["active"],snap["streaks"])
                    np.testing.assert_array_equal(paths[name],result["route"])
            print(arm,"all clean and noisy evaluation choices confirmed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out","source","cache","vision","previous"):
        parser.add_argument("--"+k,type=Path,required=True)
    check(**vars(parser.parse_args()))
