"""Task 00286. CPU checks on chronology, state, optimization and pre-update forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hidden_data import ARMS, order
from loop_model import BRANCHES
from loop_train import restore
from priming_audit import load, require
from priming_cache import grid
from reserve_model import Reserve, available
from reserve_train import losses
import shared_vision
from start_model import from_start
import stream_data
from stream_model import TIMES, scan


def replay(indices, matches, frozen, candidate, threshold, initial, event=None):
    """Independent state machine for a precomputed prediction sequence."""
    picked = dict(initial)
    route = np.full(len(indices), -1, np.int8)
    following, learn = route.copy(), route.copy()
    choice = np.zeros(len(indices), bool)
    for i in indices:
        s = int(matches[i])
        if s < 0:
            if event is not None and event[i] >= 0:
                k = int(event[i])
                require(k not in picked and i >= 3, "Duplicate or premature activation")
                picked[k] = following[i] = k
                learn[i-3:i+1] = k
            continue
        used = route[i] = picked[s]
        errors = {-1:frozen[i], s:candidate[i]}
        if errors[used] > threshold:
            choice[i] = True
            if frozen[i] != candidate[i]:
                picked[s] = min(errors, key=errors.get)
        following[i] = picked[s]
        if picked[s] == s or errors[picked[s]] > threshold:
            learn[i] = s
    return dict(route=route, after=following, learnslot=learn, probe=choice)


def identity(cache, previous):
    manifest = json.loads((cache/"manifest.json").read_text())
    require(manifest["Visible"] == json.loads((previous/"manifest.json").read_text()),
            "Visible input stream mismatch")
    a,b = [load(cache/k, "stream") for k in ARMS]
    require(set(a) == set(b), "Different input fields")
    for name in ("length","target","pixels"):
        require(torch.equal(a[name],b[name]), "Different sequence or future")
    stream_data.disjoint()
    print("Visible input identity and matched training targets verified")


def chronology(cache, source, folder):
    stream, default = load(cache,"stream"), load(cache,"default")
    ctl = load(folder,"controller")
    trace = load(source/"Run","Budget_calibrate_trace")
    _, base = available(trace)
    require(ctl["threshold"] == 4*base, "Wrong threshold")
    idle = (~trace[-1024:,6:10].bool().any(0)).nonzero().flatten().tolist()
    found = scan(stream["z"], stream["length"], default["loss"], base, idle)
    require(torch.equal(found["event"],ctl["event"]) and torch.equal(found["route"],ctl["match"]),
            "Discovery or opening mismatch")
    threshold = ctl["threshold"]
    n = len(ctl["match"])
    expected = replay(range(n),ctl["match"].tolist(),default["loss"].tolist(),
                      ctl["spare"].tolist(),threshold,{},ctl["event"].tolist())
    for field, values in expected.items():
        np.testing.assert_array_equal(ctl[field].numpy(),values)
    which = ctl["route"] < 0
    expected_loss = torch.where(which,default["loss"],ctl["spare"])
    require(torch.equal(expected_loss,ctl["loss"]), "Incorrect feedback loss")
    live = load(folder,"live")
    require(torch.equal(live[which], default["prediction"][which]), "Wrong live default forecast")
    print(folder.name, "verified all causal choices and credit assignments")
    return ctl


def weights(folder, ctl, source, previous):
    base = load(source/"Run", "Budget")
    traces = load(folder, "trace")
    ids = {k["slot"]:(ctl["learnslot"] == k["slot"]).nonzero().flatten() for k in ctl["keys"]}
    require(set(traces) == set(ids), "Training trace slots")
    for slot,rows in ids.items():
        require(traces[slot].shape == (len(rows)//4,2), "Training trace length")
        # Recompute the loss on every trained batch after the trigger. Forecast
        # weights are constant on the four assigned examples even across gaps.
        end = len(rows)//4*4
        indices = rows[4:end].reshape(-1,4)
        expected = ctl["spare"][indices].mean(1)
        torch.testing.assert_close(traces[slot][1:].sum(1),expected,atol=2.e-6,rtol=1.e-5)
    prior, same = base, True
    for t in TIMES:
        snap = load(folder,str(t))
        slots = {k["slot"] for k in ctl["keys"] if k["at"] <= t}
        require(snap["rows"] == t and slots == set(snap["states"]) == set(snap["active"])
                == set(snap["pending"]), "Invalid checkpoint contents")
        updates = torch.zeros(4)
        for s in slots:
            idx = ids[s][ids[s] < t]
            updates[s] = len(idx)//4
            require(torch.equal(idx[len(idx)//4*4:],snap["pending"][s]), "Queue mismatch")
            require(snap["states"][s][-1] == updates[s], "Starting state optimizer clock")
            matches = (ctl["match"][:t] == s).nonzero().flatten()
            active = int(ctl["after"][matches[-1]]) if len(matches) else s
            require(snap["active"][s] == active, "Incorrect saved route")
        for name in BRANCHES:
            clocks = snap["adam"][name][-1].flatten()
            require(torch.equal(clocks-base["adam"][name][-1].flatten(),updates), "Adam clock")
        changed = snap["adam"]["up"][-1].flatten() != prior["adam"]["up"][-1].flatten()
        for group in ("model","adam"):
            require(set(snap[group]) == set(base[group]), "Unexpected tensors")
            for k, value in snap[group].items():
                ref = prior[group][k]
                for x,y in (zip(value,ref,strict=True) if group == "adam" else [(value,ref)]):
                    if k in BRANCHES:
                        x,y = x[~changed],y[~changed]
                    require(torch.equal(x,y), "Protected value changed "+k)
        if folder.name == "Visible":
            old = load(previous/"Run"/"Learned",str(t))
            same &= all(torch.equal(old["model"][k],v) for k,v in snap["model"].items())
            same &= old["states"].keys() == snap["states"].keys() and all(
                torch.equal(x,y) for s in slots
                for x,y in zip(old["states"][s],snap["states"][s],strict=True))
        prior = snap
    if folder.name == "Visible":
        print("All Visible model and state checkpoints equal vm-00270 Learned", same)
    print(folder.name,"verified masks, moments, clocks, pending indices and batch losses")
    return ids


@torch.no_grad()
def next_batches(cache, folder, source, codec, ctl, ids):
    stream = load(cache, "stream")
    live = load(folder,"live")
    net, _ = restore(source/"Run","Budget","cpu")
    traces = load(folder,"trace")
    count, worst = 0, 0
    for t in TIMES[:-1]:
        snap = load(folder, str(t))
        net.load_state_dict(snap["model"])
        for s,assigned in ids.items():
            batch = int((assigned < t).sum())//4
            ix = assigned[4*batch:4*batch+4]
            if len(ix) != 4:
                continue
            sample = {k:v[ix] for k,v in stream.items()}
            state = snap["states"][s][0].tanh() if s in snap["states"] else torch.zeros(16,32)
            y = Reserve(net,s)(from_start(net,sample,state))
            torch.testing.assert_close(losses(codec,y,sample),traces[s][batch],rtol=0,atol=.0001)
            chosen = ctl["route"][ix] == s
            if chosen.any():
                rendered = (255*codec.paint(grid(y))[:,6]).round().clamp(0,255)
                worst = max(worst, int((rendered[chosen]-live[ix[chosen]].float()).abs().max()))
                count += int(chosen.sum())
    require(worst <= 1,"Next prediction mismatch")
    print(folder.name, count, "pre-update windows verified, maximum pixel difference", worst)


def check(out, source, cache, vision, previous):
    identity(cache,previous)
    codec = shared_vision.load("cpu",folder=vision)
    with np.load(out/"evidence.npz") as evidence, np.load(out/"routes.npz") as paths:
        for arm in ARMS:
            folder = out/"Run"/arm
            ctl = chronology(cache/arm,source,folder)
            ids = weights(folder,ctl,source,previous)
            next_batches(cache/arm,folder,source,codec,ctl,ids)
            for t in TIMES:
                stem = f"{arm}_{t}"
                result = replay(order(),paths[f"{arm}Fixed_{t}"],evidence[arm],evidence[stem],
                                ctl["threshold"],load(folder,str(t))["active"])
                np.testing.assert_array_equal(paths[stem],result["route"])
            print(arm, "all sequential test choices match independent replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "source", "cache", "vision", "previous"):
        parser.add_argument("--"+k, type=Path, required=True)
    check(**vars(parser.parse_args()))
