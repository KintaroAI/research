"""Task 00288. Read-only CPU verification of feedback, timing, forecasts and learning."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from bursts_audit import ARMS, check_noise, runs
import bursts_data
import confirm_checks as C
import hidden_checks
import hidden_data
from priming_audit import load, require
from printed_read import read
import shared_vision
import stream_data as D
from stream_model import TIMES


def check_intervals(mask, visits):
    """Independently place chronological runs and enforce clean intermissions."""
    require(mask.dtype == bool and mask.shape == (63000,), "Invalid training mask")
    placed = runs(mask)
    counts = Counter()
    for a,b in placed:
        v = next(v for v in visits if v["start"] <= a < v["stop"])
        require(max(6000,v["start"])+8 <= a and b+8 <= v["stop"], "Burst near a visit boundary")
        counts[v["kind"],b-a] += 1
    expected = {("R",2):22, ("R",3):20, ("N",2):43, ("N",3):45}
    require(counts == expected, "Unexpected numbers of training bursts")
    rng = np.random.default_rng([288,1])
    selected = []
    for k in ("R","N"):
        sizes = [2]*expected[k,2]+[3]*expected[k,3]
        rng.shuffle(sizes)
        candidates = [x for v in visits if v["kind"] == k
                      for x in range(max(6000,v["start"])+8, v["stop"]-10)]
        rng.shuffle(candidates)
        j = 0
        for start in candidates:
            stop = start+sizes[j]
            if all(stop+8 <= left or start >= right+8 for left,right in selected):
                selected.append((start,stop))
                j += 1
                if j == len(sizes):
                    break
    require(sorted(selected) == placed, "Unexpected shuffled burst positions")
    return placed


def durations(cache):
    # A, D, O always have six observed clips. The later sources are stored
    # in four equally sized runs of constant duration before the shuffle.
    clips = np.concatenate([np.full(3000,6)] +
                           [np.repeat([6,7,9,11], n//4) for n in (12000,24000,24000)])
    clips = clips[D.order()]
    np.testing.assert_array_equal(load(cache,"stream")["length"].numpy(),clips)
    return 4*clips+8


def compare(out, previous, arms=ARMS, reference=None):
    """Require clean-prefix identity. Report any divergence between policies."""
    root = out/"Run"
    first = arms[0]
    if reference is None:
        C.compare_runs(out,previous)
    else:
        old = reference/"Run"/first
        for name in ("controller","trace","live",*map(str,TIMES)):
            baseline, actual = load(old,name), load(root/first,name)
            if name.isdigit():
                actual.pop("band")
            require(C.same(baseline,actual), "Control differs from reference at "+name)
        print(first,"matched reference training")
    ref = load(root/first,"controller")["learnslot"]
    for arm in arms[1:]:
        folder = root/arm
        diff = (load(folder,"controller")["learnslot"] != ref).nonzero().flatten()
        trace_same = C.same(load(root/first,"trace"),load(folder,"trace"))
        print(arm, "assignments differing from",first, len(diff), "equal training traces", trace_same)
        if not len(diff):
            require(trace_same,"Different losses on identical training examples")
        for t in TIMES:
            a,b = load(root/first,str(t)),load(folder,str(t))
            equal = {k:C.same(a[k],b[k]) for k in ("model","adam","states","pending")}
            if not len(diff) or int(diff[0]) >= t:
                require(all(equal.values()),"State diverged before differing credit")
            print(arm,t,"equal to",first,equal)


def policy(folder, cache, source, previous, codec, need, evidence, routes, flips):
    ctl = C.chronology(folder,cache,source,need)
    require(torch.isfinite(ctl["spare"]).all() and torch.isfinite(ctl["loss"]).all(),
            "Nonfinite forecast error")
    ids = hidden_checks.weights(folder,ctl,source,previous)
    hidden_checks.next_batches(cache,folder,source,codec,ctl,ids)
    for t in TIMES:
        snap = load(folder,str(t))
        require(snap["active"].keys() == snap["streaks"].keys(), "Incorrect saved key set")
        for k,wins in snap["streaks"].items():
            prior = ctl["streak"][:t][ctl["match"][:t] == k]
            require(wins == (int(prior[-1]) if len(prior) else 0), "Confirmation state mismatch")
        clean, noisy = [f"{folder.name}{suffix}_{t}" for suffix in ("","Noisy")]
        C.check_evidence(evidence,clean,noisy,mask=flips)
        selected = evidence["match_"+clean]
        for label,default in ((clean,"default"), (noisy,"defaultNoisy")):
            result = C.replay(hidden_data.order(),selected,evidence[default],evidence[label],
                              ctl["threshold"],need,snap["active"],snap["streaks"])
            np.testing.assert_array_equal(routes[label],result["route"])
    print(folder.name,"verified all frozen choices including saved streaks",flush=True)
    return ctl


def decode(images):
    """Read each +7 page with the original cell-by-cell reader."""
    labels = np.empty((len(images),16),np.uint8)
    for i in range(0,len(images),512):
        block = images[i:i+512]
        for c in range(16):
            labels[i:i+len(block),c] = read(block,np.full(len(block),c),16)[0]
    return labels


def latency(wrong, duration):
    """Wrong choices up to the first correct selection. Its forecast costs no delay."""
    first = np.flatnonzero(~wrong)
    if not len(first):
        return None,None
    count = int(first[0])
    return count,int(duration[:count].sum())


def changes(visits):
    """Count R/N transitions even on either side of intervening other contexts."""
    rn = [i for i,v in enumerate(visits) if v["kind"] in ("R","N")]
    transitions, repeats = [], []
    for before,now in zip(rn,rn[1:]):
        (repeats if visits[now]["kind"] == visits[before]["kind"] else transitions).append(now)
    require(len(transitions) == 15 and len(repeats) == 4, "Incorrect visit order")
    groups = dict(changes=transitions[1:], repeats=repeats,
                  s_returns=[i for i,v in enumerate(visits) if v["kind"] == "S"][1:])
    return groups


def verify_counts(row, vectors, indices):
    """Sum independently decoded errors and decisions over explicit window indices."""
    for field,vec in vectors.items():
        if field != "wrong_frames" or field in row:
            require(row[field] == int(vec[indices].sum()), "Incorrect "+field)
    require(row["windows"] == indices.size and row["glyphs"] == 16*indices.size, "Incorrect totals")


def verify_bursts(summary, placed, kind, duration, vectors, after_wrong):
    wrong = vectors["wrong_routes"]
    for length in (2,3):
        row = summary[str(length)]
        starts = [a for a,b in placed if b-a == length]
        require(row["starts"] == starts and row["count"] == len(starts), "Burst membership")
        require(row["by_kind"] == Counter(kind[starts]), "Burst sources")
        rows = np.array([np.arange(a,a+length+8) for a in starts])
        verify_counts(row,vectors,rows)
        verify_counts(row["misleading"],vectors,rows[:,:length])
        verify_counts(row["following"],vectors,rows[:,length:])
        for j,ids in enumerate(rows):
            # Observe the stored choice after each outcome. A restoration
            # after the last clean outcome still counts without a ninth sample.
            flips = ids[:length][vectors["false_switches"][ids[:length]]]
            for name,index in (("clean_",ids[length:]),("",ids[ids > flips[0]] if len(flips) else [])):
                wait = 0
                if len(index) and wrong[index[0]]:
                    restored = np.flatnonzero(~after_wrong[index])
                    wait = int(restored[0])+1 if len(restored) else None
                elapsed = None if wait is None else int(duration[index[:wait]].sum())
                require(row[name+"latency"][j] == wait and row[name+"frames"][j] == elapsed,
                        "Incorrect burst recovery timing")


def verify_live(arm, summary, visits, kinds, duration, placed, noise, ctl, truth, shown, pred):
    """Reconstruct visits from the schedule. Identities are available only for scoring."""
    report = summary["arms"][arm]
    n = len(kinds)
    pos = np.arange(n)
    route,after,learn,match = (ctl[k].numpy() for k in ("route","after","learnslot","match"))
    want = np.select([kinds == "N",kinds == "S"],[0,3],default=-1)
    wrong = route != want
    modified = (match != -1) & (route != after)
    false = modified & ~wrong
    extra = (learn >= 0) & (learn != want)
    missed = (want >= 0) & (learn != want)
    first = np.zeros(n,bool)
    recovered = np.zeros(n,bool)
    waits, frames = [], []
    for visit in visits:
        a,b = visit["start"],visit["stop"]
        first[a] = True
        recovered[a:b] = (~wrong[a:b]).cumsum() > 0
        count,elapsed = latency(wrong[a:b],duration[a:b])
        waits.append(count)
        frames.append(elapsed)
    second = np.roll(first,1)
    vectors = dict(errors=(truth != pred).sum(1), displayed_errors=(shown != pred).sum(1),
                   wrong_routes=wrong, wrong_frames=wrong*duration, false_switches=false,
                   missed_assignments=missed, extra_assignments=extra)
    verify_bursts(report["late"]["bursts"],placed,kinds,duration,vectors,after != want)
    vectors.pop("wrong_frames")
    vectors.update(revisions=modified, false_after_noise=false & noise, false_after_clean=false & ~noise,
                   probes=ctl["probe"].numpy(), streaks=ctl["streak"].numpy() != 0,
                   before_correct=~recovered, after_correct=recovered & wrong, assignment_errors=learn != want)
    rn = np.isin(kinds,["R","N"])
    paired = rn | (kinds == "S")
    ok = truth == pred

    def check(row, indices):
        verify_counts(row,vectors,indices)
        for name,mask in (("first",first),("second",second),("after_two",~first & ~second)):
            verify_counts(row[name],vectors,indices[mask[indices]])
        for key,mask in (("paired",paired),("outside_first_pair",paired & ~first)):
            ix = indices[mask[indices] & (indices%2 == 0)]
            values = ok[ix] & ok[ix+1]
            hits = int(values.sum())
            expected = dict(hits=hits,n=values.size,pct=100*hits/values.size) if values.size else None
            require(row[key] == expected, "Paired score mismatch")

    for i,(v,row) in enumerate(zip(visits,summary["visits"],strict=True)):
        require(all(row[k] == value for k,value in v.items()),"Wrong visit")
        trace = row["arms"][arm]
        require(trace["latency"] == waits[i] and trace["first_route"] == int(route[v["start"]])
                and trace["first_after"] == int(after[v["start"]]), "Wrong visit entry")
        check(trace,pos[v["start"]:v["stop"]])
    groups = changes(visits)
    for period,a,b in (("whole",0,n),("early",0,6000),("late",6000,n)):
        detail = report[period]
        ix = pos[a:b]
        check(detail["all"],ix)
        check(detail["rn"],ix[rn[ix]])
        for key in D.COUNTS:
            check(detail["kinds"][key],ix[kinds[ix] == key])
        for key,mask in (("noise",noise),("ordinary",~noise & rn)):
            observed = ix[mask[ix]]
            verify_counts(detail[key],vectors,observed)
            for k in ("R","N"):
                verify_counts(detail[key]["kinds"][k],vectors,observed[kinds[observed] == k])
        for key,group in groups.items():
            ids = [i for i in group if a <= visits[i]["start"] < b]
            parts = [pos[visits[i]["start"]:min(b,visits[i]["stop"])] for i in ids]
            block = detail[key]
            check(block,np.concatenate(parts) if parts else ix[:0])
            expected = [waits[i] if waits[i] is not None and visits[i]["start"]+waits[i] < b
                        else None for i in ids]
            durations = [frames[i] if w is not None else None for i,w in zip(ids,expected,strict=True)]
            require(block["visits"] == [i+1 for i in ids] and block["latency"] == expected
                    and block["frames"] == durations, "Change timing mismatch")
            for unit,trials in (("windows",expected),("frames",durations)):
                require(block["within_100_"+unit] == sum(t is not None and t <= 100 for t in trials),
                        "Incorrect 100-"+unit+" result")
    for slot in (0,3):
        q = report["queues"][str(slot)]
        ids = np.flatnonzero(learn == slot)
        used = len(ids)-len(ids)%4
        trained = ids[:used]
        require(q["pending"] == (ids[used:]+1).tolist() and q["updates"] == used//4
                and q["assigned"] == len(ids) and q["trained"] == used, "Incorrect training counts")
        require(q["by_source"] == {k:int((kinds[trained] == k).sum()) for k in D.COUNTS}
                and q["trained_wrong_source"] == int(extra[trained].sum())
                and q["trained_displayed_reversals"] == int(noise[trained].sum()), "Wrong source counts")
    print(arm,"verified live predictions, bursts, transitions and both duration measures",flush=True)


def decision(summary):
    late = {arm:summary["arms"][arm]["late"] for arm in ARMS}
    def order(arm):
        waits = late[arm]["changes"]["latency"]
        return late[arm]["rn"]["errors"], (np.inf if None in waits else sum(waits))

    ranks = sorted(ARMS,key=order)
    current = summary["decision"]
    require(ranks == current["ranking"] and ranks[0] == current["preferred"], "Wrong policy ranking")
    old = late["Two"]["rn"]
    for arm in ("Three","Four"):
        new = late[arm]["rn"]
        tests = late[arm]["changes"]
        before,after = old["false_switches"],new["false_switches"]
        reduction = (before-after)*100/before if before else None
        reduced = reduction is not None and reduction >= 90
        saved = old["errors"]-new["errors"]
        def passes(values):
            return len(values) == 11 and all(x is not None and x <= 100 for x in values)
        quick = passes(tests["latency"])
        result = dict(false_reduction_pct=reduction, reduced=reduced, errors_saved=saved,
                      fewer_errors=saved>0, within_100_windows=quick, within_100_frames=passes(tests["frames"]),
                      passed=quick and saved > 0 and reduced)
        require(result == current["vs_two"][arm], "Incorrect policy decision")
    print("Confirmed live ranking",ranks)


def check(out, source, cache, vision, previous):
    visits = D.schedule()
    mask = bursts_data.noise()
    placed = check_intervals(mask,visits)
    flips = bursts_data.test_noise()
    check_noise(flips)
    require(bursts_data.ARMS == ARMS, "Unexpected profiles")
    require((out/"manifest.json").read_bytes() == (cache/"manifest.json").read_bytes(),
            "Manifest differs from cache")
    C.check_stream(cache,mask=mask)
    duration = durations(cache)
    compare(out,previous)
    codec = shared_vision.load("cpu",folder=vision)
    truth = decode(load(cache,"truth").numpy())
    shown = truth.copy()
    shown[mask] = decode(load(cache,"stream")["pixels"][:,6].numpy()[mask])
    kinds = np.concatenate([np.repeat(v["kind"],v["stop"]-v["start"]) for v in visits])
    summary = json.loads((out/"visits.json").read_text())
    with np.load(out/"timeline.npz") as f:
        timeline = dict(f)
    np.testing.assert_array_equal(timeline["noise"],mask)
    np.testing.assert_array_equal(timeline["duration"],duration)
    np.testing.assert_array_equal(timeline["actual"],[D.KINDS.index(k) for k in kinds])
    with np.load(out/"evidence.npz") as evidence, np.load(out/"routes.npz") as paths:
        C.check_evidence(evidence,"default","defaultNoisy",mask=flips)
        for j,arm in enumerate(ARMS):
            folder = out/"Run"/arm
            ctl = policy(folder,cache,source,previous,codec,j+1,evidence,paths,flips)
            for key in ("route","match","learnslot","after","event","streak","probe","loss"):
                np.testing.assert_array_equal(timeline[key][j],ctl[key].numpy())
            require(timeline["threshold"][j] == ctl["threshold"],"Timeline threshold")
            pred = decode(load(folder,"live").numpy())
            np.testing.assert_array_equal((pred == truth).sum(1),timeline["hits"][j])
            np.testing.assert_array_equal((pred == shown).sum(1),timeline["displayed_hits"][j])
            verify_live(arm,summary,visits,kinds,duration,placed,mask,ctl,truth,shown,pred)
    decision(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out","source","cache","vision","previous"):
        parser.add_argument("--"+key, type=Path, required=True)
    check(**vars(parser.parse_args()))
