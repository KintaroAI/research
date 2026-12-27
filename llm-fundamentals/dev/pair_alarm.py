"""F00080. A causal alarm over the lower of two archived pre-update excerpt losses."""

import argparse
from collections import deque
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np


ORDERS = ("SG", "GS")
CLOCKS = (128, 512)
SOURCES = {64:"prefix",68:"natural",74:"swap",67:"shuffle",72:"ordered"}


def require(test, message):
    if not test:
        raise ValueError(message)


class Alarm:
    """Exactly the F35 raw comparison, followed by read-only diagnostics after latching."""

    def __init__(self, width):
        require(width in CLOCKS, "Unexpected reference length")
        self.window = deque(maxlen=width+4)
        self.t = 0
        self.first = None

    def observe(self, live, saved):
        require(math.isfinite(live) and math.isfinite(saved), "Invalid observation")
        self.t += 1
        self.window.append(min(float(live),float(saved)))
        if len(self.window) < self.window.maxlen:
            return None
        values = list(self.window)
        past = values[:-4]
        baseline = sum(past) / len(past)
        sd = math.sqrt(sum((x-baseline)**2 for x in past) / len(past))
        limit = baseline + max(.1, 3*sd)
        actual = sum(values[-4:])/4
        if actual > limit and self.first is None:
            self.first = self.t
        return [baseline, sd, actual, limit, actual-limit]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(folder, num, order):
    summary = folder/"summary.json"
    meta = json.loads(summary.read_bytes())
    arm = meta["arms"][order]["winner"]
    path = folder/(order+"-winner.npz")
    with np.load(path, allow_pickle=False) as z:
        live,saved,routed,choice,best = (z[k] for k in ("live","saved","routed","choice","best"))
        n = len(live)
        for array in (live, saved, routed, choice, best):
            require(array.shape == (n,) and np.isfinite(array).all(), "Malformed trace")
        require(np.array_equal(best,choice) and np.array_equal(saved < live,best), "Not the lower-loss winner")
        require(all(t.dtype == np.float64 and np.all(t >= 0) for t in (live,saved,routed)), "Not loss vectors")
        if num in (64,67,72):
            lag = meta["starts"][order]["delay"]
            require(arm["end"] == 8192 and n == 8192-lag and
                    np.array_equal(z["total"][lag:],routed), "Paired excerpt bounds")
            require(len(arm["visits"]) == 32 and arm["second"]["length"] == n-2048, "Origin and visits")
            for i,entry in enumerate(arm["visits"]):
                ix = n-2048+64*i
                for k,data in (("live",live),("saved",saved),("routed",routed)):
                    require(entry["length"] == 64 and float(data[ix:ix+64].mean()) == entry[k],
                            "Return block mismatch")
        else:
            require(arm["end"] == n == {68:6144,74:512}[num], "Partial continuation")
            require(float(routed.mean()) == arm["both"] and np.bincount(choice,minlength=2).tolist()
                    == arm["updates"], "Unmatched continuation")
    return dict(summary=digest(summary),scores=digest(path),length=n), [live.tolist(),saved.tolist()]


def segment(signal, readings, first, offset, end):
    eligible = list(range(max(offset,first),end))
    require(eligible, "No complete windows")
    crossed = [i for i in eligible if readings[i][4] > 0]
    def event(i):
        mu,sd,actual,threshold,margin = readings[i]
        return dict(row=i+1-offset, absolute=i+1, remaining=end-i-1, recent=signal[i-3:i+1],
                    mean=mu,sd=sd,actual=actual,limit=threshold,margin=margin)
    return dict(n=end-offset,scored=len(eligible),offset=offset,crossings=len(crossed),
                first=event(crossed[0]) if crossed else None,
                peak=event(max(eligible,key=lambda i:readings[i][4])))


def assess(width, paired, continuations=None):
    alarm = Alarm(width)
    rows = []
    def advance(model, start):
        for a,b in zip(*model,strict=True):
            start.append(min(a,b))
            rows.append(alarm.observe(a,b))

    signal = []
    advance(paired, signal)
    n = len(signal)
    result = {name:segment(signal,rows,width+3,left,right) for name,left,right in
              (("opening",0,n-2048),("returns",n-2048,n))}
    require(alarm.first == next((v["first"]["absolute"] for v in result.values() if v["first"]), None),
            "Wrong prefix latch")
    passed = alarm.first is None
    if continuations is not None:
        from copy import deepcopy
        history = deepcopy(alarm)
        for name,model in continuations.items():
            alarm = deepcopy(history)
            del signal[n:]
            del rows[n:]
            advance(model, signal)
            section = segment(signal,rows,width+3,n,len(signal))
            section["latched"] = alarm.first
            result[name] = section
            passed &= (alarm.first is None if name == "H" else
                       alarm.first is not None and n < alarm.first <= n+16)
    return dict(segments=result,passed=passed)


def study(paths):
    ledgers,files,gates = {},{},{}
    def inputs(num):
        for order in ORDERS:
            k = str(num)+order
            files[k],ledgers[k] = read(paths[num],num,order)
    for num in (64,68,74):
        inputs(num)
    for num in (68,74):
        meta = json.loads((paths[num]/"summary.json").read_bytes())
        require(meta["source"]==files["64SG"]["summary"],"F64 provenance")
    require(all(len(ledgers["64"+order][0])==8176 for order in ORDERS), "Prefix length changed")
    for width in CLOCKS:
        main = {order:assess(width,ledgers["64"+order],
                         {"H":ledgers["68"+order],"X":ledgers["74"+order]}) for order in ORDERS}
        gates[str(width)] = dict(main=main,primary=all(x["passed"] for x in main.values()),stress=None,passed=False)
    if any(k["primary"] for k in gates.values()):
        for num in (67,72):
            inputs(num)
        for width in CLOCKS:
            gate = gates[str(width)]
            if gate["primary"]:
                stress={k:assess(width,ledgers[k]) for k in ("67SG","67GS","72SG","72GS")}
                gate.update(stress=stress,passed=all(v["passed"] for v in stress.values()))
    chosen = next((w for w in CLOCKS if gates[str(w)]["passed"]), None)
    return dict(files=files,clocks=gates,selected=chosen),ledgers


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","page"),nargs="?")
    p.add_argument("--out",type=Path,required=True)
    for arg in SOURCES.values():
        p.add_argument("--"+arg,type=Path,required=True)
    args = p.parse_args()
    return args.action,args.out,{n:getattr(args,k) for n,k in SOURCES.items()}


def run(out, paths):
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Use a fresh directory")
    result,raw = study(paths)
    for name,data in (("summary",result),("losses",raw)):
        (out/(name+".json")).write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    print("selected",result["selected"])
    for clock,g in result["clocks"].items():
        print(clock,g["primary"],g["passed"])
        for label,c in {**g["main"],**(g["stress"] or {})}.items():
            print(label,*[(k,z["first"] and z["first"]["row"],round(z["peak"]["margin"],5))
                          for k,z in c["segments"].items()])


def page(out):
    keys = ("summary.json","losses.json","comparison.html")
    template=Path(__file__).with_name("pair_alarm.html.in").read_text()
    html=template.replace("__RESULTS__",(out/keys[0]).read_text().strip())
    html=html.replace("__LOSSES__",(out/keys[1]).read_text().strip())
    (out/keys[2]).write_text(html)
    (out/"SHA256SUMS").write_text("".join(f"{digest(out/name)}  {name}\n" for name in keys))


if __name__=="__main__":
    action,out,paths = arguments()
    if action == "run":
        run(out,paths)
    elif action == "page":
        page(out)
    else:
        raise SystemExit("Expected run or page")
