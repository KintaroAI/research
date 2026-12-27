"""F00090 · Compare pooled and winner-specific prediction error histories on fixed traces."""

import argparse
from collections import Counter, deque
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np

from branch_gate import Gate
from pair_alarm import digest, read, require


SOURCES = {64:"base", 67:"second", 68:"plain", 72:"ordered", 85:"window", 87:"shifts"}
PREFIX = ("64", "67", "72")
QUIET = (*PREFIX, "68", "85H", "H")
SWAPPED = ("85ae", "ae")
STRESS = ("io", "nt", "bp", "mw", "ck", "qz")
CASES = (*QUIET, *SWAPPED, *STRESS)
ORDERS = ("SG", "GS")
CUTS = (.03, .15)
RULES = ("pooled", "personal")
# One row per observation. Losses are available during warmup. Other entries start at row 132.
FIELDS = ("live", "saved", "pooled_limit", "live_limit", "saved_limit",
          "fallback_wins", "pooled_margin", "personal_margin", "pooled_run", "personal_run")


def threshold(values):
    require(len(values)==128, "A complete reference is required")
    m = sum(values)/128
    return m + max(.1, 3*math.sqrt(sum((x-m)**2 for x in values)/128))


class Compare:
    """At most 128 losses per winner and 4 recent wins, plus the F81 reference instrument."""

    def __init__(self):
        self.f81 = Gate()
        self.recent = deque()
        self.past = [deque(maxlen=128), deque(maxlen=128)]
        self.personal_run = 0
        self.first = None

    def observe(self, live, saved):
        require(math.isfinite(live) and math.isfinite(saved) and min(live,saved)>=0,
                "Expected nonnegative finite scores")
        if len(self.recent)==4:
            who, old = self.recent.popleft()
            self.past[who].append(old)
        self.recent.append((int(saved<live), min(live,saved)))
        pooled = self.f81.observe(min(live,saved))
        if self.f81.step<132:
            return (live, saved)+(0.,)*(len(FIELDS)-2)
        # Reuse the pooled threshold for any learner with fewer than 128 prior wins.
        base = threshold(list(self.f81.loss)[:128])
        limits = [threshold(q) if len(q)==128 else base for q in self.past]
        fallback = sum(len(self.past[w])<128 for w,_ in self.recent)
        margin = sum(v-limits[w] for w,v in self.recent)/4
        self.personal_run = self.personal_run+1 if margin>0 else 0
        if self.personal_run==4 and self.first is None:
            self.first = self.f81.step
        return live, saved, base, *limits, fallback, pooled, margin, self.f81.streak, self.personal_run

    def apply(self, losses):
        return np.array([self.observe(float(a),float(b)) for a,b in zip(*losses,strict=True)])


def outcomes(first, damage):
    """Nonpositive delay means the alarm had already latched in the matched prefix."""
    timing = "silent" if first is None else "preempted" if first<=0 else "early" if first<=16 else "late"
    if damage is None:
        return timing, {}
    def grade(cut):
        if timing=="preempted":
            return timing
        if damage>cut:
            return {"early":"hit", "late":"delayed", "silent":"miss"}[timing]
        return "quiet" if timing=="silent" else "false"
    return timing, {str(c):grade(c) for c in CUTS}


def segment(key, state, trace, damage):
    n = len(trace)
    offset = state.f81.step-n
    start = max(0,131-offset)
    x = trace[start:]
    require(len(x)>0,"Insufficient observations")
    report = dict(n=n, offset=offset, scored=len(x), fallback=int(np.count_nonzero(x[:,5])),
                  fallback_wins=int(x[:,5].sum()), damage=damage)
    for j,latched in enumerate([state.f81.first,state.first]):
        margins = x[:,6+j]
        run = x[:,8+j]
        first = latched-offset if latched else None
        timing, grades = outcomes(first, damage)
        candidates = np.flatnonzero(run>=4)
        evidence = start+1+int(candidates[0]) if len(candidates) else None
        require(timing=="preempted" or first==evidence,"Invalid latch")
        report[RULES[j]] = dict(first=first, timing=timing, grades=grades,
                               evidence=evidence, high=int((margins>0).sum()), longest=int(run.max()),
                               peak=float(margins.max()), peak_at=start+1+int(margins.argmax()),
                               expected=(first is None if key in QUIET else timing=="early")
                               if key in (*QUIET,*SWAPPED) else None)
    return report


def grade(cases):
    results = {}
    for name in RULES:
        rows = [d[name] for d in cases.values()]
        controls = all(d["expected"] is not False for d in rows)
        current = [cases[k+"-"+o][name] for k in STRESS for o in ORDERS]
        counts = {str(c):dict(Counter(d["grades"][str(c)] for d in current)) for c in CUTS}
        reliable = {c:controls and set(table)=={"hit","quiet"} for c,table in counts.items()}
        results[name] = dict(controls=controls, counts=counts, reliable=reliable)
    result = results["personal"]
    for label in ("hit","false"):
        count = 0
        for key in STRESS:
            for order in ORDERS:
                d = cases[key+"-"+order]
                a,b = [d[m]["grades"] for m in RULES]
                count += any((a[c]==label and b[c]!=label if label=="hit" else
                              a[c]!=label and b[c]==label) for c in a)
        result["lost_hits" if label=="hit" else "new_false"] = count
    result["io_early"] = sum(cases["io-"+o]["personal"]["timing"]=="early" for o in ORDERS)
    result["useful"] = result["controls"] and not result["lost_hits"] and not result["new_false"] and result["io_early"]==2
    return results


def source_id(key):
    return int(key) if key in (*PREFIX,"68") else 85 if key.startswith("85") else 87


def sources(folders):
    """Read existing paired controls only. No corpus access, model loading or new training."""
    headers, refs = {}, {}
    for num,folder in folders.items():
        headers[num] = json.loads((folder/"summary.json").read_bytes())
        refs[num] = {"summary.json":digest(folder/"summary.json")}
    for num in (64,67,68,72):
        require(headers[num]["passed"]==(num!=72),"Unexpected parent verdict")
    require(headers[68]["source"]==headers[72]["source"]==refs[64]["summary.json"] and
            headers[85]["source"]["base"]==refs[67]["summary.json"],"Wrong starting pair")
    require(headers[87]["order"]==headers[68]["data"]["order"]!=headers[85]["data"]["order"],
            "Wrong continuation order")
    streams,damage = {},{}
    for key in CASES:
        num = source_id(key)
        root = folders[num]
        for order in ORDERS:
            row = key+"-"+order
            name = order+"-winner.npz"
            if num in (64,67,68,72):
                _,streams[row] = read(root,num,order)
                damage[row] = None
            else:
                if num==85:
                    label = "plain" if key=="85H" else "altered"
                    model = headers[num]["controls"][label][order]
                    before,after = model["initial"],model["at"]["512"]
                else:
                    label = key
                    model = headers[num]["arms"][key][order]
                    before,after = model["initial"],model["final"]
                name = label+"/"+name
                initial = headers[67 if num==85 else 64]["arms"][order]["winner"]["probes"]["8192"]
                require(initial=={k:v for k,v in before.items() if k!="H"},"Mismatched start")
                deltas = {k:after["probes"][k]["routed"]-v["routed"] for k,v in initial.items()}
                require(len(deltas)==4 and deltas==after["result"]["damage"],"Old cost mismatch")
                damage[row] = max(deltas.values())
                with np.load(root/name,allow_pickle=False) as z:
                    check = (z["saved"]<z["live"]).astype(int)
                    require(check.shape==(512,) and np.array_equal(check,z["choice"]) and
                            np.array_equal(check,z["best"]) and
                            np.bincount(check,minlength=2).tolist()==model["updates"],"Wrong control")
                    streams[row] = [z["live"].tolist(),z["saved"].tolist()]
                    if key=="H":
                        full = folders[68]/(order+"-winner.npz")
                        with np.load(full,allow_pickle=False) as original:
                            for field in z.files:
                                np.testing.assert_array_equal(z[field],original[field][:512])
            refs[num][name] = digest(root/name)
    for num in (64,68):
        for filename,h in refs[num].items():
            require(headers[87]["sources"][str(num)][filename]==h,"F87 lineage changed")
    for n,folder in folders.items():
        known = {line.split()[1].lstrip("*"):line.split()[0] for line in
                 (folder/"SHA256SUMS").read_text().splitlines() if line.strip()}
        require(all(known[name]==h for name,h in refs[n].items()),"Source checksum mismatch "+str(n))
    return headers,refs,streams,damage


def study(folders):
    headers,refs,streams,damage = sources(folders)
    traces,states,cases = {},{},{}
    for key in CASES:
        num = source_id(key)
        for order in ORDERS:
            name = key+"-"+order
            if key in PREFIX:
                state = Compare()
                states[name] = state
            else:
                state = deepcopy(states[("67" if num==85 else "64")+"-"+order])
            traces[name] = state.apply(streams[name])
            result = segment(key,state,traces[name],damage[name])
            cases[name] = result
            p = result["pooled"]
            require(p["expected"] is not False,"Unexpected pooled control "+name)
            if num==85:
                control = headers[85]["checks"][order]["plain" if key=="85H" else "altered"]
                require(p["first"]==control["delay"],"Second start timing")
                np.testing.assert_array_equal(traces[name][:,6],control["margins"])
            if num==87:
                previous = headers[87]["arms"][key][order]
                require(p["first"]==previous["gate"]["first"] and p["grades"]==previous["status"],
                        "F87 parity "+name)
                np.testing.assert_array_equal(traces[name][:,6],previous["gate"]["margins"])
                if key=="H":
                    np.testing.assert_array_equal(traces[name],traces["68-"+order][:512])
    return dict(fields=FIELDS,inputs=refs,cases=cases,results=grade(cases)),traces


def run(out,folders):
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Use an empty directory for the run")
    result,traces = study(folders)
    np.savez_compressed(out/"traces.npz",**traces)
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result["results"],indent=2))


def page(out):
    template = Path(__file__).with_name("personal_alarm.html.in").read_text()
    with np.load(out/"traces.npz",allow_pickle=False) as z:
        payload = {k:z[k].tolist() for k in z.files}
    page = template.replace("__REPORT__",(out/"summary.json").read_text().strip())
    page = page.replace("__TRACES__",json.dumps(payload,separators=(",",":"),allow_nan=False))
    (out/"comparison.html").write_text(page)
    names = ("summary.json","traces.npz","comparison.html")
    (out/"SHA256SUMS").write_text("".join(f"{digest(out/name)}  {name}\n" for name in names))


def arguments(verify=False):
    p = argparse.ArgumentParser(description=__doc__)
    if not verify:
        p.add_argument("action",choices=["run","page"])
    for name in (*SOURCES.values(),"out"):
        p.add_argument("--"+name,type=Path,required=True)
    a = p.parse_args()
    return getattr(a,"action","verify"),a.out,{i:getattr(a,k) for i,k in SOURCES.items()}


if __name__=="__main__":
    method,path,inputs = arguments()
    if method=="run":
        run(path,inputs)
    else:
        page(path)
