"""Task 00285. Verify the order, readout isolation and live predictions on CPU."""
import argparse
from pathlib import Path

import numpy as np
import torch

from loop_model import BRANCHES
from priming_audit import load, require
from reserve_model import available, recruit
from stream_data import disjoint, schedule
from stream_model import ARMS, TIMES, routes_for


def chronology(cache, source, out):
    disjoint()
    run = out/"Run"
    ctl = load(run, "controller")
    stream = load(cache, "stream")
    default = load(cache, "default")
    keys = ctl["keys"]
    z, length = stream["z"], stream["length"]
    trace = load(source/"Run", "Budget_calibrate_trace")
    _, baseline = available(trace)
    idle = (~trace[-1024:, 6:10].bool().any(0)).nonzero().flatten().tolist()
    require(idle == ctl["idle"] and baseline == ctl["baseline"], "Calibration changed")
    event = torch.full_like(ctl["event"], -1)
    route = event.clone()
    last = 0
    for j,k in enumerate(keys):
        t = k["at"]
        require(last+4 <= t <= len(z) and k["slot"] == idle[j], "Slot order")
        route[last:t] = routes_for(keys[:j], z[last:t], length[last:t], t)
        require((route[t-4:t] == -1).all(), "Trigger on a matched prediction")
        loss = float(default["loss"][t-4:t].mean())
        found = recruit(z[t-4:t], length[t-4:t], loss, baseline)
        require(found["enabled"] and not any(found["positions"]), "Trigger evidence")
        for field,val in found.items():
            require(torch.equal(k[field], val) if field == "code" else k[field] == val,
                    "Incorrect recruitment record")
        event[t-1] = k["slot"]
        print("Trigger", t, k["slot"], "error ratio", loss/baseline)
        last = t
    route[last:] = routes_for(keys, z[last:], length[last:], len(z))
    assignment = route.clone()
    for k in keys:
        assignment[k["at"]-4:k["at"]] = k["slot"]
    for name, value in (("learnslot",assignment), ("route",route), ("event",event)):
        require(torch.equal(ctl[name], value), "Inconsistent "+name)
    live = [load(run/arm,"live") for arm in ARMS]
    for predictions in live:
        require(torch.equal(predictions[route < 0], default["prediction"][route < 0]),
                "Altered default predictions")
    with np.load(out/"previews.npz") as preview:
        ix = preview["index"]
        for v in schedule():
            require(set(range(v["start"],v["start"]+4)) <= set(ix) and v["stop"]-1 in ix,
                    "Missing visit boundary")
        np.testing.assert_array_equal(preview["target"], stream["pixels"][ix,6].numpy())
        for name in ("opening","last"):
            views = load(cache, "views")
            np.testing.assert_array_equal(preview[name], views[name][ix].numpy())
        np.testing.assert_array_equal(preview["prediction"], torch.stack([x[ix] for x in live]).numpy())
    print("Verified live default forecasts, routes and previews")
    return ctl


def weights(out, source, ctl):
    base = load(source/"Run","Budget")
    ids = {k["slot"]:(ctl["learnslot"] == k["slot"]).nonzero().flatten() for k in ctl["keys"]}
    for arm in ARMS:
        trace = load(out/"Run"/arm, "trace")
        require(set(ids) == set(trace), "Unexpected training curves")
        for s, rows in ids.items():
            require(trace[s].shape == (len(rows)//4,2) and torch.isfinite(trace[s]).all(), "Trace")
        previous, clocks = base, {}
        for t in TIMES:
            snap = load(out/"Run"/arm, str(t))
            count = {k["slot"]:int((ids[k["slot"]] < t).sum()) for k in ctl["keys"] if k["at"] <= t}
            require(snap["rows"] == t and count.keys() == snap["states"].keys() ==
                    snap["pending"].keys(), "Invalid state availability")
            steps = {s:n//4 for s,n in count.items()}
            for s,n in count.items():
                require(torch.equal(ids[s][4*steps[s]:n], snap["pending"][s]), "FIFO mismatch")
                state = snap["states"][s]
                require(len(state) == 4 and state[-1].item() == steps[s], "State optimizer clock")
                if steps[s] == clocks.get(s):
                    for v, w in zip(state, previous["states"][s], strict=True):
                        require(torch.equal(v,w), "Inactive state changed")
            for group in ("model","adam"):
                require(snap[group].keys() == base[group].keys(), "Unexpected checkpoint keys")
                for name, value in snap[group].items():
                    ref = previous[group][name]
                    tensors = zip(value,ref,strict=True) if group == "adam" else [(value,ref)]
                    for new,old in tensors:
                        if name not in BRANCHES:
                            require(torch.equal(new,old), "Shared value changed "+name)
                            continue
                        for s in range(4):
                            if steps.get(s,0) == clocks.get(s,0):
                                require(torch.equal(new[s],old[s]), "Inactive slot changed")
                    if group == "adam" and name in BRANCHES:
                        inc = value[-1].flatten()-base[group][name][-1].flatten()
                        require(inc.tolist() == [steps.get(s,0) for s in range(4)], "Adam clock")
            previous, clocks = snap, steps
        print(arm, "verified frozen parameters, moments, queues and updates", clocks)


@torch.no_grad()
def check_bank(out, source, cache, vision, ctl):
    from loop_train import restore
    from priming_cache import spatial
    import shared_vision
    from start_bank import histories, query

    saved = load(out/"Run","bank")
    data = load(cache,"stream")
    model, _ = restore(source/"Run", "Budget", "cpu")
    codec = shared_vision.load("cpu", folder=vision)
    first = {}
    for x, meta in histories():
        first.setdefault(x[:4].tobytes(), (x,meta))
    states, codes, sources = [], [], []
    for x, meta in first.values():
        raw = torch.from_numpy(x[None])
        key = spatial(codec.codes(raw[:,:4]))
        state = model.remember(key, torch.ones(1,dtype=torch.long), off=True)[0][0]
        states.append(state)
        codes.append(spatial(codec.codes(raw[:,4:]))[0].double().mean((0,1)))
        sources.append(meta)
    require(sources == saved["sources"], "Wrong bank membership")
    torch.testing.assert_close(saved["states"], torch.stack(states), rtol=0, atol=.002)
    torch.testing.assert_close(saved["signatures"], torch.stack(codes), rtol=0, atol=.002)
    for key in ctl["keys"]:
        slot, t = key["slot"], key["at"]
        q = query({k:data[k][t-4:t] for k in ("z","length")})
        d = (saved["signatures"]-q).square().mean(1).sqrt()
        cpu = (torch.stack(codes)-q).square().mean(1).sqrt()
        i = int(d.argmin())
        require(torch.equal(d,saved["distances"][slot]) and i == saved["choices"][slot]
                and int(cpu.argmin()) == i, "Wrong nearest neighbour")
        print("Bank", len(states), "slot", slot, "choice", i, sources[i],
              "best distances", d.sort().values[:2].tolist())


@torch.no_grad()
def next_predictions(out, source, cache, vision, ctl):
    """Independently predict each slot's next batch from every saved prefix."""
    from loop_train import restore
    from priming_cache import grid
    from reserve_model import Reserve
    from reserve_train import losses
    from start_model import from_start
    import shared_vision

    model, _ = restore(source/"Run", "Budget", "cpu")
    codec = shared_vision.load("cpu", folder=vision)
    bank = load(out/"Run","bank")
    data = load(cache,"stream")
    n, worst = 0, 0
    for arm in ARMS:
        folder = out/"Run"/arm
        live, trace = load(folder,"live"), load(folder,"trace")
        for t in TIMES[:-1]:
            snap = load(folder, str(t))
            model.load_state_dict(snap["model"])
            for key in ctl["keys"]:
                slot = key["slot"]
                ids = (ctl["learnslot"] == slot).nonzero().flatten()
                batch = int((ids < t).sum())//4
                ix = ids[4*batch:4*batch+4]
                if len(ix) < 4:
                    continue
                if slot in snap["states"]:
                    state = snap["states"][slot][0].tanh()
                elif arm == "Retrieved":
                    state = bank["states"][bank["choices"][slot]].clamp(-1+1.e-6, 1-1.e-6)
                else:
                    state = torch.zeros(16,32)
                sample = {k:v[ix] for k,v in data.items()}
                forecast = Reserve(model,slot)(from_start(model,sample,state))
                errors = losses(codec, forecast, sample)
                torch.testing.assert_close(errors, trace[slot][batch], atol=.0001, rtol=0)
                # A trigger updates the new branch but used the default forecast live.
                chosen = ctl["route"][ix] == slot
                if chosen.any():
                    rendered = (255*codec.paint(grid(forecast))[:,6]).round().clamp(0,255)
                    diff = (rendered[chosen]-live[ix[chosen]].float()).abs()
                    worst = max(worst, int(diff.max()))
                    n += int(chosen.sum())
    require(worst <= 1, "Forecast changed before assigned update")
    print("Next batches from saved prefixes", n, "live windows, max pixel difference", worst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","source","cache","vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    controller = chronology(args.cache, args.source, args.out)
    weights(args.out, args.source, controller)
    check_bank(**vars(args), ctl=controller)
    next_predictions(**vars(args), ctl=controller)
