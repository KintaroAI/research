"""F00087. Test F81's alarm without acting on it, across individual spelling swaps."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

import branch_gate
import swapped_vowels as original
from swapped_vowels import original as pair, te


ORDERS = ("SG", "GS")
SWAPS = ("io", "nt", "bp", "mw", "ck", "qz")
CONTROLS = ("H", "ae")
CUTS = (0.03, 0.15)
N = 512
OLD = ("old-S", "end-S", "old-G", "end-G")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def change(array, key):
    if key == "H":
        return array
    if key not in ("ae", *SWAPS):
        raise ValueError("Unexpected spelling")
    if key == "ae":
        return original.swap(array)
    table = torch.arange(256, device=array.device)
    i, j = map(ord, key)
    table[i], table[j] = j, i
    return table[array]


def rows_bytes(rows):
    return rows.cpu().numpy().astype(np.uint8).tobytes()


def prepare(raw, probes, key):
    stream = change(raw[:N], key)
    new = {**probes, "H":change(probes["H"], key)}
    check(torch.equal(change(stream, key),raw[:N]), "Stream reversal")
    check(torch.equal(change(new["H"], key),probes["H"]), "Probe reversal")
    check(stream.shape==(N,129) and new["H"].shape==(N,129), "Excerpt length")
    return stream,new,dict(targets=int((stream[:,1:] != raw[:N,1:]).sum()),
                           contexts=int((stream[:,0] != raw[:N,0]).sum()),
                           train=te.digest(rows_bytes(stream)), probe=te.digest(rows_bytes(new["H"])))


def monitor(prefix, trace):
    """Measure F81 after generating the trace. Neither branch can see the alarm."""
    gate = branch_gate.Gate()
    for x in prefix:
        gate.observe(x)
    check(gate.first is None and gate.step==8176, "F64 prefix mismatch")
    margins,counts=[],[]
    for a,b in zip(trace["live"],trace["saved"],strict=True):
        margins.append(gate.observe(min(a,b)))
        counts.append(gate.streak)
    first=gate.first-len(prefix) if gate.first else None
    return dict(first=first, longest=max(counts), peak=max(margins),
                peak_at=1+int(np.argmax(margins)), positive=sum(x>0 for x in margins),
                early_peak=max(margins[:16]), margins=margins, streaks=counts)


def timing(first):
    if first is None:
        return "silent"
    check(1<=first<=N,"Alarm outside the continuation")
    return "early" if first<=16 else "late"


def category(first, damage, cut):
    if damage>cut:
        return dict(early="hit",late="delayed",silent="miss")[timing(first)]
    return dict(early="false_early",late="false_late",silent="quiet")[timing(first)]


def grade(arms, keys):
    result={}
    for cut in CUTS:
        totals=Counter(arms[k][o]["status"][str(cut)] for k in keys for o in ORDERS)
        harmed=sum(totals[name] for name in ("hit","delayed","miss"))
        n=sum(totals.values())
        covers = 0<harmed<n
        result[str(cut)]=dict(counts=dict(totals),harmed=harmed,safe=n-harmed,
                              covers_both=covers,reliable=covers and totals["hit"]+totals["quiet"]==n)
    return result


def measure(prefix, model, trace, origin):
    check(set(trace)=={"live","saved","choice","best","routed"}, "Unexpected trace")
    check(all(len(v)==N and np.isfinite(v).all() for v in trace.values()), "Incomplete or invalid scores")
    check(np.array_equal(trace["choice"],trace["best"]) and
          np.array_equal(trace["choice"],trace["saved"]<trace["live"]), "Not Winner")
    initial=model["initial"]
    final=model["at"][str(N)]
    old=origin["probes"]["8192"]
    check({k:initial[k] for k in OLD}==old,"Old skill at start")
    scores=pair.costs(initial,final["probes"])
    check(scores==final["result"],"Invalid endpoint")
    updates=np.bincount(trace["choice"],minlength=2).tolist()
    check([a+b for a,b in zip(origin["steps"]["8192"],updates,strict=True)]==final["steps"],
          "Optimizer clock drift")
    gate=monitor(prefix,trace)
    peak=scores["peak"]
    return dict(initial=initial,final=final,updates=updates,g=model["g"],online=float(trace["routed"].mean()),
                worst=max(scores["damage"],key=scores["damage"].get),gate=gate,timing=timing(gate["first"]),
                status={str(cut):category(gate["first"],peak,cut) for cut in CUTS})


def controls(path, order):
    with np.load(path/(order+"-winner.npz"), allow_pickle=False) as arr:
        return {k:arr[k][:N].copy() for k in arr.files}


def parity(a, order, archive, model, trace):
    expected=archive["arms"][order]["winner"]
    check(expected["end"]==N and model=={k:v for k,v in expected.items() if k!="online_gain"},
          "F74 Winner checkpoint mismatch")
    exact=controls(a.altered,order)
    for key,scores in trace.items():
        np.testing.assert_array_equal(scores,exact[key])
    name=order+"-winner.pt"
    def state(folder):
        return torch.load(folder/name,map_location="cpu",weights_only=True)
    pair.slow.compare(state(a.out/"ae"),state(a.altered))


def parents(a):
    paths={"64":a.base,"68":a.plain,"74":a.altered}
    seals={}
    for label,folder in paths.items():
        seal={line.split()[1].lstrip("*"):line.split()[0] for line in
              (folder/"SHA256SUMS").read_text().splitlines() if line.strip()}
        names=["summary.json"]+[o+"-winner.npz" for o in ORDERS]
        if label!="68":
            names.extend(o+"-winner.pt" for o in ORDERS)
        seals[label]={name:te.digest((folder/name).read_bytes()) for name in names}
        check(all(h==seal[name] for name,h in seals[label].items()),"Source checksum mismatch "+label)
    source,plain,altered=(json.loads((p/"summary.json").read_bytes()) for p in paths.values())
    check(source["passed"] and plain["passed"] and
          plain["source"]==altered["source"]==seals["64"]["summary.json"] and
          altered["plain"]==seals["68"]["summary.json"],"F64 lineage")
    check(source["seed"]==plain["seed"]==altered["seed"]==2701 and
          plain["data"]==altered["data"],"Different starting seed or text order")
    check(plain["script"]==te.digest(Path(pair.__file__).read_bytes()) and
          altered["script"]==te.digest(Path(original.__file__).read_bytes()),"Different training code")
    return source,plain,altered,seals


def experiment(a):
    if not __debug__:
        raise RuntimeError("Run without -O for the upstream parity checks")
    te.configure()
    source,plain,altered,seals=parents(a)
    seed=source["seed"]
    raw,tests,tape,meta=pair.data(seed)
    check(meta==plain["data"],"F68 data mismatch")
    prefix={o:branch_gate.read(a.base,o) for o in ORDERS}
    if a.action=="run":
        a.out.mkdir(parents=True,exist_ok=True)
        if any(a.out.iterdir()):
            raise FileExistsError("Choose a fresh output directory")
    records=dict(script=te.digest(Path(__file__).read_bytes()),gate=te.digest(Path(branch_gate.__file__).read_bytes()),
                 sources=seals,seed=seed,order=meta["order"],torch=str(torch.__version__),
                 device=torch.cuda.get_device_name(),data={},arms={})
    for key in (*CONTROLS,*SWAPS):
        stream,readout,info=prepare(raw,tests,key)
        records["data"][key]=info
        records["arms"][key]={}
        case=argparse.Namespace(action=a.action,base=a.base,out=a.out/key)
        if a.action=="run":
            case.out.mkdir()
        for order in ORDERS:
            start=source["arms"][order]["winner"]
            if key=="H":
                model=plain["arms"][order]["winner"]
                trace=controls(a.plain,order)
                file=case.out/(order+"-winner.npz")
                if a.action=="run":
                    np.savez(file,**trace)
                else:
                    with np.load(file,allow_pickle=False) as stored:
                        for k,v in trace.items():
                            np.testing.assert_array_equal(v,stored[k])
            else:
                # This is the original F74 Winner procedure, given only the first 512 excerpts.
                model,trace=pair.run(case,order,"winner",start,seed,stream,readout,tape)
                check(model["end"]==N and model["both"]==float(trace["routed"].mean()),"Endpoint changed")
                if key=="ae":
                    parity(a,order,altered,model,trace)
            r=measure(prefix[order],model,trace,start)
            if key in CONTROLS:
                check(r["gate"]["first"]==({"H":None,"ae":6}[key]),"F81 control timing")
            records["arms"][key][order]=r
            print(a.action,key,order,"targets",info["targets"],"first",r["gate"]["first"],
                  "loss",r["final"]["result"]["peak"],r["status"],flush=True)
    records["controls"]=grade(records["arms"],CONTROLS)
    records["stress"]=grade(records["arms"],SWAPS)
    if a.action=="run":
        te.save_json(a.out,records)
    else:
        check(json.loads((a.out/"summary.json").read_bytes())==records,"Run mismatch")
    print("Stress cases",records["stress"],flush=True)


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","verify","page"))
    for name in ("base","plain","altered","out"):
        p.add_argument("--"+name,type=Path,required=True)
    return p.parse_args()


if __name__=="__main__":
    args=cli()
    if args.action=="page":
        from smaller_shifts_page import render
        render(args.out)
    else:
        experiment(args)
