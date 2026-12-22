"""Tasks 00289–290. CPU reference for the visual channels and feedback clocks."""
import argparse
from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import torch

from band_audit import ARMS, validate
import bursts_checks as B
import bursts_data
import confirm_checks as C
import hidden_checks
import hidden_data
from priming_audit import load, require
import shared_vision
import stream_data as D
from stream_model import TIMES, scan


def verify_strips(actual, kinds, test):
    """Recreate both independent draws, then permute full strips in the specified pool."""
    n = len(kinds)
    require(actual.shape == (3,n,2,64) and actual.dtype == np.uint8,"Invalid strip dimensions")
    rng = np.random.default_rng([289,1+int(test)])
    p = np.select([kinds == "R",kinds == "N"],[.25,.75],default=.5)
    direction = rng.uniform(size=n) < p
    raw = rng.integers(22,30,(n,128),dtype=np.uint8).reshape(n,2,2,32)
    raw[np.arange(n),:,direction.astype(int),:] += 16
    pixels = raw.reshape(n,2,64)
    indices = np.arange(n)
    pool = indices[np.isin(kinds,["R","N"]) & (indices >= (0 if test else 6000))]
    order = pool.copy()
    rng.shuffle(order)
    indices[pool] = order
    for a in (0,1,2):
        require(np.array_equal(actual[a],pixels if a != 2 else pixels[indices]),
                "Strip pixels or shuffle differ")
    totals = actual.reshape(3,n,2,2,32).sum(axis=(2,4))
    right = totals[...,1] > totals[...,0]
    require(np.array_equal(right[0],direction) and np.array_equal(right[2],direction[indices]),
            "Wrong brightness ordering")
    return right


def cues(out, cache, kinds):
    with np.load(cache/"band.npz") as generated, np.load(out/"band.npz") as saved:
        require(set(saved) == set(generated) == {"live","test"},"Missing band recording")
        for k in saved:
            np.testing.assert_array_equal(saved[k],generated[k],strict=True)
        live = saved["live"]
        right = verify_strips(live,kinds,False)
        tests = np.repeat(["A","D","O","Discs","R","N","S"],[896,896,512,1024,1536,1536,1536])
        opened = verify_strips(saved["test"],tests,True)
    require((load(cache,"views")["opening"][:,-2:] == 22).all(),"Live band covered content")
    for kind in ("A","D","O","R","N","S"):
        for x,_ in hidden_data.test(kind,True):
            require((x[:,0,-2:] == 22).all(),"Open band covered content")
    print("Matched opening pixels, seeded strips, cue directions and within-pool shuffles",flush=True)
    return live,right,opened


def favored(counts, key, right):
    """The direction test includes the exact one-fifth boundary."""
    nf,rf,ns,rs = counts
    if min(nf,ns) < 32:
        return None
    gap = Fraction(rs,ns)-Fraction(rf,nf)
    if abs(gap) < Fraction(1,5):
        return None
    return key if (gap > 0) == bool(right) else -1


def replay(match, frozen, spare, threshold, right, enabled, *, event=None, snapshot=None, order=None,
           required=2):
    """Step in observation order, with isolated states for each matching opening.

    Live feedback updates calibration before window 6001 only. An open evaluation
    starts with a private copy of the saved votes and never updates the counts.
    """
    require(required in (2,3),"Unsupported shortcut length")
    n = len(match)
    live = snapshot is None
    if live:
        active, wins, counts, first = {}, {}, {}, {}
        order = range(n)
    else:
        active, wins = dict(snapshot["active"]),dict(snapshot["streaks"])
        counts, first = deepcopy(snapshot["band"]["counts"]),dict(snapshot["band"]["first"])
    vectors = {k:np.full(n,-1,np.int8) for k in ("route","after","learnslot")}
    vectors.update(streak=np.zeros(n,np.int8),probe=np.zeros(n,bool))
    shortcut = np.zeros(n,bool)
    checkpoints = {}

    def state():
        return deepcopy(dict(active=active,streaks=wins,band=dict(counts=counts,first=first)))

    for i in order:
        if live and i in TIMES:
            checkpoints[i] = state()
        key = int(match[i])
        if key < 0:
            if live and event[i] >= 0:
                s = int(event[i])
                require(i >= 3 and s not in active,"Invalid recruitment")
                active[s],wins[s] = s,0
                vectors["after"][i] = s
                vectors["learnslot"][i-3:i+1] = s
            continue
        current = active[key]
        vectors["route"][i] = current
        other = key if current == -1 else -1
        estimates = {-1:float(frozen[i]),key:float(spare[i])}
        high = estimates[current] > threshold
        vectors["probe"][i] = high
        pair = counts.setdefault(key,[0,0,0,0])
        remembered = first.setdefault(key,False)
        calibrating = live and i < 6000
        if calibrating and not high:
            col = 0 if current == -1 else 2
            pair[col] += 1
            pair[col+1] += int(right[i])
        win = high and estimates[other] < estimates[current]
        # Training credit is awarded on this comparison before a possible delay.
        if (win and other == key) or (not win and current == key) or min(estimates.values()) > threshold:
            vectors["learnslot"][i] = key
        wins[key] = wins[key]+1 if win else 0
        can_use = enabled and (i if live else snapshot["rows"]) >= 6000
        support = can_use and win and favored(pair,key,right[i]) == other
        # Every win starting with the first must support a shortcut. Once any
        # strip fails it cannot requalify until the next streak on that key.
        complete = support and (wins[key] == 1 or remembered)
        first[key] = bool(complete and wins[key] < required)
        shortcut[i] = wins[key] == required and complete
        if wins[key] == 4 or shortcut[i]:
            active[key],wins[key] = other,0
        vectors["after"][i],vectors["streak"][i] = active[key],wins[key]
    if live:
        checkpoints[n] = state()
    return vectors,checkpoints,shortcut


def chronology(folder, default, found, right, wins=2):
    ctl = load(folder,"controller")
    require(ctl["threshold"] == 4*found["baseline"], "Wrong comparison threshold")
    require(torch.equal(ctl["match"],found["route"]) and torch.equal(ctl["event"],found["event"])
            and C.same(ctl["keys"],found["keys"]), "Changed opening detection")
    require(torch.isfinite(ctl["spare"]).all() and torch.isfinite(ctl["loss"]).all(),
            "Invalid branch error")
    vectors,snaps,short = replay(ctl["match"].numpy(),default["loss"].numpy(),ctl["spare"].numpy(),
                               ctl["threshold"],right,folder.name != "Four",event=ctl["event"].numpy(),
                               required=wins)
    for field,values in vectors.items():
        np.testing.assert_array_equal(values,ctl[field].numpy(),strict=True)
    use = ctl["route"] < 0
    require(torch.equal(torch.where(use,default["loss"],ctl["spare"]),ctl["loss"]),
            "Feedback consulted the wrong prediction")
    live = load(folder,"live")
    require(torch.equal(live[use],default["prediction"][use]), "Changed frozen live forecast")
    for t,snapshot in snaps.items():
        recorded = load(folder,str(t))
        for field in ("band","active","streaks"):
            require(C.same(snapshot[field],recorded[field]),f"{folder.name} {t} incorrect {field} state")
    print(folder.name,"matched live choices, assignments, cue votes and all saved counts",
          snaps[6000]["band"]["counts"],flush=True)
    return ctl,short


def openings(cache):
    first = []
    for k in D.KINDS:
        batch = load(cache,"test_"+k)
        z = batch["z"]
        first.append(z[torch.arange(len(z)),z.shape[1]-batch["length"]])
    return torch.cat(first)


def open_choices(folder, keys, threshold, first, right, evidence, routes, flips, wins=2):
    """Verify eligibility independently from the keys recorded by the training scan."""
    match = np.full(len(first),-1,np.int8)
    best = np.full(len(first),np.inf)
    for tick in TIMES:
        for key in keys:
            if key["at"] > tick:
                continue
            distance = (first-key["code"]).square().mean((1,2)).sqrt().numpy()
            take = (distance < key["threshold"]) & (distance < best)
            match[take],best[take] = key["slot"],distance[take]
        name = f"{folder.name}_{tick}"
        np.testing.assert_array_equal(match,evidence["match_"+name])
        snap = load(folder,str(tick))
        noisy = f"{folder.name}Noisy_{tick}"
        C.check_evidence(evidence,name,noisy,mask=flips)
        for record,base in ((name,"default"),(noisy,"defaultNoisy")):
            values,_,_ = replay(match,evidence[base],evidence[record],threshold,right,
                                folder.name != "Four",snapshot=snap,order=hidden_data.order(),
                                required=wins)
            np.testing.assert_array_equal(values["route"],routes[record])
    print(folder.name,"matched every open choice from its saved controller state",flush=True)


def timing(arm, late, right, shortcut, visits, kinds, noise, blocks, wins=2):
    """Relate the generated cue to the underlying task, independently of feedback."""
    wrong = right != (kinds == "N")
    changes = late["changes"]
    starts = [visits[i]["start"] for i in B.changes(visits)["changes"] if visits[i]["start"] >= 6000]
    require(len(starts) == 11,"Unexpected number of late changes")
    first = np.add.outer(starts,np.arange(wins))
    if wins == 3:
        require(int((~wrong[first]).all(1).sum()) == changes["cue_support"],
                "Incorrect three-strip support on true changes")
    quick = sum(bool(wait) and bool(shortcut[a+wait-1])
                for a,wait in zip(starts,changes["latency"],strict=True))
    require(quick == changes["shortcuts"] and late["shortcuts"] == int(shortcut.sum()),
            "Incorrect short-switch totals")
    for k,label in (("frames","mean_frames"),("latency","mean_windows")):
        series = changes[k]
        mean = None if None in series else float(np.mean(series))
        require(changes[label] == mean, "Incorrect mean delay")
    for length in (2,3):
        group = late["bursts"][str(length)]
        selected = [wrong[a:b] for a,b in blocks if b-a == length]
        require(sum(int(x.sum()) for x in selected) == group["cue_wrong"]
                and sum(x[:2].all() for x in selected) == group["cue_both_wrong"],
                "Incorrect cue counts during reversals")
        if wins == 3:
            require(sum(x.all() for x in selected) == group["cue_all_wrong"],
                    "Incorrect all-wrong cue count")
    following = np.concatenate([np.arange(b,b+8) for _,b in blocks])
    ix = np.arange(6000,len(kinds))
    groups = dict(R=ix[kinds[ix] == "R"],N=ix[kinds[ix] == "N"],noise=np.flatnonzero(noise),
                  following=following,changes=first.ravel())
    groups["rn"] = np.r_[groups["R"],groups["N"]]
    for key,idx in groups.items():
        n = int(wrong[idx].sum())
        require(late["cue"][key] == dict(windows=len(idx),wrong=n,wrong_pct=100*n/len(idx)),
                f"{arm} incorrect cue rate {key}")


def measure(timeline, arm, kinds, blocks):
    """Recount the costs of both shortcut policies directly from their timelines."""
    r = ARMS.index(arm)
    route = timeline["route"][r]
    want = np.where(kinds == "N",0,-1)
    wrong = route != want
    false = (~wrong) & (timeline["after"][r] != want)
    duration = timeline["duration"]
    errors = 16-timeline["hits"][r].astype(np.int64)
    rn = np.flatnonzero((np.arange(len(wrong)) >= 6000) & np.isin(kinds,("R","N")))
    # Segment in R/N occurrence order, so intervening other visits do not
    # affect whether a true change is counted.
    starts = rn[1:][want[rn[1:]] != want[rn[:-1]]]
    changes = np.zeros(len(wrong),bool)
    for i in starts:
        stop = i
        while stop < len(wrong) and kinds[stop] == kinds[i] and wrong[stop]:
            stop += 1
        require(stop < len(wrong) and kinds[stop] == kinds[i], "Unresolved change")
        changes[i:stop] = True
    burst, recovery = np.zeros_like(changes),np.zeros_like(changes)
    for a,b in blocks:
        burst[a:b+8] = True
        recovery[b:b+8] = True
    return dict(errors=int(errors[rn].sum()), false_switches=int(false[rn].sum()),
                wrong_routes=int(wrong[rn].sum()), change_windows=int(changes.sum()),
                change_frames=int(duration[changes].sum()), burst_windows=int((burst & wrong).sum()),
                burst_frames=int(duration[burst & wrong].sum()), burst_errors=int(errors[burst].sum()),
                recovery_windows=int((recovery & wrong).sum()),
                recovery_frames=int(duration[recovery & wrong].sum()),
                recovery_errors=int(errors[recovery].sum()))


def differences(two, three):
    comp = {}
    for arm in ARMS:
        row = dict(two=two[arm],three=three[arm])
        for label,base in (("saved_vs_two",two[arm]),("saved_vs_four",three["Four"])):
            row[label] = {k:v-three[arm][k] for k,v in base.items()}
        comp[arm] = row
    return comp


def prior_comparison(out, prior, timeline, kinds, blocks):
    """Require unchanged stimuli, comparable evidence and the same training trajectory."""
    require((out/"manifest.json").read_bytes() == (prior/"manifest.json").read_bytes(),
            "Changed stimuli or burst masks from vm-00274")
    with np.load(prior/"band.npz") as old, np.load(out/"band.npz") as new:
        for k in ("live","test"):
            np.testing.assert_array_equal(new[k],old[k],strict=True)
    with np.load(prior/"timeline.npz") as file:
        before = dict(file)
    for k in ("actual","duration","noise","threshold","right","band","match","event"):
        np.testing.assert_array_equal(timeline[k],before[k],strict=True)
    for arm in ARMS:
        old,now = (p/"Run"/arm for p in (prior,out))
        a,b = load(old,"controller"),load(now,"controller")
        for key in ("keys","threshold","spare","learnslot"):
            require(C.same(a[key],b[key]),f"{arm} changed {key} from vm-00274")
        for key in ("route","after","loss","streak","probe"):
            stop = len(kinds) if arm == "Four" else 6000
            require(torch.equal(a[key][:stop],b[key][:stop]),f"{arm} changed control {key}")
        require(C.same(load(old,"trace"),load(now,"trace")),f"{arm} changed update losses")
        for t in TIMES:
            x,y = load(old,str(t)),load(now,str(t))
            require(x["band"]["counts"] == y["band"]["counts"], "Calibration counts changed")
            fields = x.keys() if arm == "Four" or t <= 6000 else ("model","adam","states","pending")
            require(all(C.same(x[k],y[k]) for k in fields),f"{arm} state changed at {t}")
        x,y = load(old,"live"),load(now,"live")
        for i in range(0,len(kinds),1024):
            sl = slice(i,i+1024)
            shared = a["route"][sl] == b["route"][sl]
            require(torch.equal(x[sl][shared],y[sl][shared]),f"{arm} common live image drift")
        print(arm,"matched vm-00274 credit, losses, optimizer, weights and common images",flush=True)
    totals = [{arm:measure(line,arm,kinds,blocks) for arm in ARMS}
              for line in (before,timeline)]
    require(totals[0]["Four"] == totals[1]["Four"],"Changed Four costs")
    return differences(*totals)


def decision(summary, comparison=None):
    base,test,control = (summary["arms"][arm]["late"] for arm in ARMS)
    before,after = (item["changes"]["frames"] for item in (base,test))
    faster = None not in before+after and sum(after) < sum(before)
    fewer = test["rn"]["false_switches"] < control["rn"]["false_switches"]
    fewer_errors = test["rn"]["errors"] < control["rn"]["errors"]
    useful = faster and fewer and fewer_errors
    beats = test["rn"]["errors"] < base["rn"]["errors"]
    expected = dict(faster=faster,fewer_false=fewer,fewer_errors=fewer_errors,useful=useful,
                    beats_four=beats,adoption_candidate=useful and beats)
    if comparison is not None:
        require(summary["comparison"] == comparison, "Invalid vm-00274 cost comparison")
        savings = comparison["Aligned"]["saved_vs_two"]
        prefer = savings["false_switches"] > 0 and savings["errors"] > 0
        expected.update(prefer_three=prefer,adoption_candidate=useful and beats and prefer,
                        repeat=0 < comparison["Aligned"]["saved_vs_four"]["errors"] <= 16)
    require(summary["decision"] == expected,"Incorrect timing or adoption decision")
    print("Verified live criteria",expected,flush=True)


def preview(out, cache, live):
    with np.load(out/"previews.npz") as saved:
        ids = saved["index"]
        x = load(cache,"views")["opening"][ids].numpy()
        for j,opening in enumerate(saved["opening"]):
            require(np.array_equal(opening[:,:-2],x[:,:-2])
                    and np.array_equal(opening[:,-2:],live[j,ids]),"Preview opening changed")


def check(out, source, cache, vision, previous, reference, wins=2, prior=None):
    validate(wins,prior)
    visits = D.schedule()
    kinds = np.concatenate([np.repeat(v["kind"],v["stop"]-v["start"]) for v in visits])
    noise,flips = bursts_data.noise(),bursts_data.test_noise()
    placed = B.check_intervals(noise,visits)
    B.check_noise(flips)
    require((out/"manifest.json").read_bytes() == (cache/"manifest.json").read_bytes(),
            "Changed cache manifest")
    C.check_stream(cache,mask=noise)
    duration = B.durations(cache)
    live,right,opened = cues(out,cache,kinds)
    B.compare(out,previous,arms=ARMS,reference=reference)
    preview(out,cache,live)
    codec = shared_vision.load("cpu",folder=vision)
    default,stream = load(cache,"default"),load(cache,"stream")
    calibration = load(source/"Run","Budget_calibrate_trace")
    _,base = C.available(calibration)
    idle = (~calibration[-1024:,6:10].bool().any(0)).nonzero().flatten().tolist()
    found = scan(stream["z"],stream["length"],default["loss"],base,idle)
    truth = B.decode(load(cache,"truth").numpy())
    shown = truth.copy()
    shown[noise] = B.decode(stream["pixels"][:,6].numpy()[noise])
    first = openings(cache)
    summary = json.loads((out/"visits.json").read_text())
    with np.load(out/"timeline.npz") as saved:
        timeline = dict(saved)
    for k,x in dict(band=live,right=right,duration=duration,noise=noise,
                    actual=[D.KINDS.index(k) for k in kinds]).items():
        np.testing.assert_array_equal(timeline[k],x)
    with np.load(out/"evidence.npz") as evidence, np.load(out/"routes.npz") as routes:
        C.check_evidence(evidence,"default","defaultNoisy",mask=flips)
        for j,arm in enumerate(ARMS):
            folder = out/"Run"/arm
            ctl,short = chronology(folder,default,found,right[j],wins)
            ids = hidden_checks.weights(folder,ctl,source,previous)
            hidden_checks.next_batches(cache,folder,source,codec,ctl,ids)
            open_choices(folder,found["keys"],ctl["threshold"],first,opened[j],evidence,routes,flips,wins)
            for k in ("route","match","learnslot","after","event","streak","probe","loss"):
                np.testing.assert_array_equal(timeline[k][j],ctl[k].numpy())
            np.testing.assert_array_equal(timeline["shortcut"][j],short)
            require(timeline["threshold"][j] == ctl["threshold"],"Incorrect threshold")
            pred = B.decode(load(folder,"live").numpy())
            np.testing.assert_array_equal((pred == truth).sum(1),timeline["hits"][j])
            np.testing.assert_array_equal((pred == shown).sum(1),timeline["displayed_hits"][j])
            B.verify_live(arm,summary,visits,kinds,duration,placed,noise,ctl,truth,shown,pred)
            timing(arm,summary["arms"][arm]["late"],right[j],short,visits,kinds,noise,placed,wins)
    comparison = None if prior is None else prior_comparison(out,prior,timeline,kinds,placed)
    decision(summary,comparison)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","source","cache","vision","previous","reference"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--wins",type=int,choices=(2,3),default=2)
    p.add_argument("--prior",type=Path)
    check(**vars(p.parse_args()))
