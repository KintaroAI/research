"""Task 00291. Replay paired strip draws against a common sequence of forecasts."""
import argparse
from functools import lru_cache
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

import band_data
from band_model import Router, preference
from folio_eval import archive
import hidden_data
from priming_audit import require
from stream_live import save
from stream_scores import RULES
import stream_data


SEEDS = range(1,513)
# The pixel index selects either the original draw or its timing shuffle.
POLICIES = {"Four":(0,3),"Two":(1,2),"Three":(1,3),"Shuffled":(2,3)}
SCHEDULES = ("live","clean","bursts")


@lru_cache(maxsize=1)
def inputs(out):
    with np.load(out/"live_inputs.npz") as f, np.load(out/"open_inputs.npz") as g:
        live, test = dict(f),dict(g)
    test["threshold"] = live["threshold"]
    live["order"] = range(len(live["match"]))
    test["order"] = hidden_data.order().tolist()
    for data in (live,test):
        for k in ("match","event","learnslot","frozen","spare","frozen_bursts","spare_bursts"):
            if k in data:
                data[k] = data[k].tolist()
        data["threshold"] = float(data["threshold"])
    return live,test


def follow(data, strips, enabled, wins, *, saved=None, bursts=False):
    """Commit each forecast first. A route with different credit invalidates reuse."""
    live = saved is None
    router = Router(strips,enabled,None if live else saved["band"],evaluate=not live,wins=wins)
    active = {} if live else saved["active"].copy()
    pending = {} if live else saved["streaks"].copy()
    match, threshold = data["match"],data["threshold"]
    suffix = "_bursts" if bursts else ""
    frozen, spare = data["frozen"+suffix],data["spare"+suffix]
    route = np.full(len(match),-1,np.int8)
    after = route.copy()
    for i in data["order"]:
        s = match[i]
        if s < 0:
            if live and (slot := data["event"][i]) >= 0:
                active[slot],pending[slot] = slot,0
                after[i] = slot
            continue
        current = active[s]
        route[i] = current
        choice = router.step(i,s,current,pending[s],frozen[i],spare[i],threshold)
        if live and choice.learn != data["learnslot"][i]:
            raise ValueError(f"Training credit changed at {i}")
        active[s],pending[s] = choice.after,choice.streak
        after[i] = choice.after
    return route,after,dict(active=active,streaks=pending,band=router.state)


@lru_cache(maxsize=2)
def schedule(test):
    # Restrict timing to R/N opportunities while keeping the held-out presentation order.
    labels = band_data.kinds(test)
    order = hidden_data.order() if test else np.arange(band_data.CUTOFF,len(labels))
    ids = order[np.isin(labels[order],("R","N"))]
    expected = np.where(labels[ids] == "N",0,-1)
    # R is in progress at the training cutoff. The held-out test begins after N.
    changes = np.flatnonzero(np.diff(expected,prepend=0 if test else -1))
    require(len(changes) == (48 if test else 11), "Unexpected number of true changes")
    return ids,expected,changes


def joint(hits):
    # Stored in R, N, S order. Intersect both orders in each of the three rules.
    paired = hits.reshape(len(RULES),len(stream_data.GAPS),-1,2,16).all(axis=(0,3))
    rates = paired.mean(axis=(1,2))*100
    return dict(joint=100*int(paired.sum())/paired.size,gap48=float(rates[-2]),gap64=float(rates[-1]))


def measure(data,route,after,test):
    ids,expected,changes = schedule(test)
    duration = data["duration"][ids]
    wrong = route[ids] != expected
    false = (~wrong) & (after[ids] != expected)
    first = changes[:,None]+np.arange(5)
    require(not wrong[first[:,-1]].any(),"Incomplete recovery at a true change")
    waits = (~wrong[first]).argmax(1)
    delays = (duration[first]*(np.arange(5) < waits[:,None])).sum(1)
    if test:
        require((route[:3328] == -1).all(),"Familiar route changed")
        hits = np.where(route[3328:,None] >= 0,data["hits"][1],data["hits"][0])
        errors = int((~hits[:3072]).sum())
        extra = joint(hits)
    else:
        hits = np.where(route[ids,None] >= 0,data["hits"][1,ids],data["hits"][0,ids])
        errors = int((~hits).sum())
        extra = {}
    return dict(errors=errors,false=int(false.sum()),wrong=int(wrong.sum()),
                wrong_frames=int(duration[wrong].sum()),delay=float(delays.mean()),
                saved=int(4*len(changes)-waits.sum()),recovery=int(wrong.sum()-waits.sum()),
                within100=int((delays <= 100).sum()),early=int((waits < 4).sum()),**extra)


def draw(out,seed):
    live,test = inputs(out)
    train_pixels,open_pixels = (band_data.strips(flag,seed=seed) for flag in (False,True))
    row = dict(seed=seed,live={},clean={},bursts={})
    paths = {key:[] for key in SCHEDULES}
    for name,(j,wins) in POLICIES.items():
        enabled = name != "Four"
        route,after,state = follow(live,train_pixels[j],enabled,wins)
        row["live"][name] = measure(live,route,after,False)
        paths["live"].append(route)
        counts = state["band"]["counts"][0]
        if name == "Four":
            row.update(counts=counts,preference=preference(counts))
        require(counts == row["counts"],"Unpaired calibration")
        require(state["active"][0] == 0,"Held-out test must follow N")
        for key in ("clean","bursts"):
            route,after,_ = follow(test,open_pixels[j],enabled,wins,saved=state,bursts=key=="bursts")
            row[key][name] = measure(test,route,after,True)
            paths[key].append(route)
    return row,{k:np.stack(v) for k,v in paths.items()}


def original(out,reference,prior):
    """The historical draw must match every chosen path, including the two-win archive."""
    row,paths = draw(out,None)
    for idx,name in enumerate(POLICIES):
        old = prior if name == "Two" else reference
        arm = "Aligned" if name in ("Two","Three") else name
        j = band_data.ARMS.index(arm)
        with np.load(old/"timeline.npz") as data:
            np.testing.assert_array_equal(paths["live"][idx],data["route"][j])
        late = json.loads((old/"visits.json").read_text())["arms"][arm]["late"]
        metric = row["live"][name]
        require((metric["errors"],metric["wrong"],metric["false"],metric["delay"]) ==
                (late["rn"]["errors"],late["rn"]["wrong_routes"],late["rn"]["false_switches"],
                 late["changes"]["mean_frames"]), "Historical live score mismatch")
        scores = json.loads((old/"summary.json").read_text())
        with np.load(old/"routes.npz") as routes:
            for key,suffix in (("clean",""),("bursts","Noisy")):
                k = arm+suffix+"_63000"
                np.testing.assert_array_equal(paths[key][idx],routes[k])
                old_row = scores[k]
                missed = sum(v["n"]-v["hits"] for v in old_row["glyphs"]["counts"].values())
                current = row[key][name]
                require((current["errors"],current["joint"],current["gap48"],current["gap64"]) ==
                        (missed,old_row["all"],old_row["gaps"]["12"]["all"],old_row["gaps"]["16"]["all"]),
                        "Historical open score mismatch")
    archive(out/"original.json",row,False)
    print("Reproduced vm-00274/275 routes, live and final open scores. Historical draw excluded.")


def worker(job):
    return draw(*job)


def run(out,reference,prior,workers):
    original(out,reference,prior)
    rows = []
    routes = {k:[] for k in SCHEDULES}
    with mp.get_context("fork").Pool(workers) as pool:
        for row,paths in pool.imap(worker,((out,s) for s in SEEDS)):
            for k in SCHEDULES:
                if rows:
                    np.testing.assert_array_equal(paths[k][0],routes[k][0][0])
                routes[k].append(paths[k])
            rows.append(row)
            if len(rows) % 32 == 0:
                print("Completed",len(rows),"paired draws",flush=True)
    require([r["seed"] for r in rows] == list(SEEDS),"Missing or reordered draw")
    save(out/"paths.npz",{k:np.stack(v) for k,v in routes.items()})
    archive(out/"draws.json",rows,False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","reference","prior"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=16)
    run(**vars(p.parse_args()))
