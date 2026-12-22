"""Task 00297. Keep one continuous board through hidden switches and actual reversals."""
import argparse
from pathlib import Path

import numpy as np

from crossing_cache import COUNT, SIZE
from folio_eval import archive
from persistence_model import Gate
from priming_audit import require
from provisional_run import Provisional
from stream_live import save

NAMES = ("Suffix","One","Two","Four","Supported","Provisional","Delayed","Informed")
KINDS = tuple(p+"_"+s for p in ("stable","rapid") for s in ("clean","short","long"))
STEPS,DRAWS = 512,128


def calendar(seed,pace):
    """No separation around true switches. The same starts support either burst length."""
    lo,hi = {"stable":(48,80),"rapid":(8,16)}[pace]
    rng = np.random.default_rng([297,seed,lo])
    base = np.empty(STEPS,np.uint8)
    i,rule = 0,seed%2
    while i<STEPS:
        j = i+int(rng.integers(lo,hi+1))
        base[i:j] = rule
        i,rule = j,1-rule
    other = np.random.default_rng([297,seed,101])
    spans = other.permutation([2]*8+[3]*8)
    # Uniform sets of starts with distance at least 13. Keep eight actions
    # clear of both ends, and at least eight between adjacent long bursts.
    starts = 8+12*np.arange(16)+np.sort(other.choice(STEPS-16-4-12*15,16,replace=False))
    masks = {"clean":np.zeros(STEPS,np.uint8)}
    for key,extension in (("short",0),("long",2)):
        noise = np.zeros(STEPS,np.uint8)
        for a,n in zip(starts,spans):
            noise[a:a+n+extension] = 1
        masks[key] = noise
    return base,masks


def address(initial,completed):
    """Use only prior transitions. The current action has not happened yet."""
    prior = np.r_[np.repeat(initial,3),completed].astype(np.int64)
    histories = np.lib.stride_tricks.sliding_window_view(prior,3)
    d = np.r_[0,np.cumsum(prior[3:])]
    a = np.arange(len(completed)+1)-d
    idx = ((a%16)*16+d%16)*8+histories@np.array([4,2,1])
    return (np.arange(COUNT)[:,None]*SIZE+idx).astype(np.int16)


def choose(cue,completed):
    """Entry j-1 of completed becomes visible when action j is to be forecast."""
    require(len(completed)==len(cue)-1,"Only completed forecasts have outcomes")
    first = int(cue[0])
    policies = (Gate(1,initial=first),Gate(2,initial=first),Gate(4,initial=first),
                Gate(shortcut=2,initial=first),Provisional(first),Provisional(first))
    paths = np.empty((1+len(policies),len(cue)),np.uint8)
    paths[0] = cue
    paths[:,0] = first
    for t,(a,d) in enumerate(completed,1):
        for j,policy in enumerate(policies,1):
            support = (cue[t-8] if t>=8 else -1) if j==6 else cue[t]
            policy.update(support,a,d,0.)
            paths[j,t] = policy.path
    return paths


def stream(kind,cache):
    pace,noise = kind.split("_")
    base,burst = zip(*((b,m[noise]) for b,m in (calendar(i,pace) for i in range(DRAWS))))
    base,burst = np.stack(base),np.stack(burst)
    actual = base ^ burst
    index = np.stack([address(i%2,a[:-1]) for i,a in enumerate(actual)])
    route = np.empty((DRAWS,COUNT,len(NAMES),STEPS),np.uint8)
    for i in range(DRAWS):
        for j in range(COUNT):
            ids = index[i,j]
            evidence = cache["cue"][ids].tolist()
            observed = cache["costs"][ids[:-1],actual[i,:-1]].tolist()
            route[i,j,:-1] = choose(evidence,observed)
            route[i,j,-1] = actual[i]  # Diagnostic, filled only after the causal decisions.
    return dict(base=base,burst=burst,actual=actual,index=index,route=route)


def stats(case,cache):
    base,actual,index,route = (case[k] for k in ("base","actual","index","route"))
    changes = np.diff(base,axis=1,prepend=base[:,:1])!=0
    # The mature pixel winner and the suffix choice are based on the same board.
    costs = cache["costs"][index[:,:,:-1],actual[:,None,:-1]]
    winners = costs.argmin(-1)
    disagree = int((route[:,:,0,1:]!=winners).sum())
    ties = int((costs[:,:,:,0]==costs[:,:,:,1]).sum())
    values = {}
    for k,name in enumerate(NAMES):
        choices = route[:,:,k]
        errors = cache["miss"][index,actual[:,None,:],choices]
        by_draw = errors.sum(-1).mean(1)
        right = choices==base[:,None,:]
        lags,unresolved = [],0
        for i in range(DRAWS):
            starts = np.flatnonzero(changes[i])
            for a,b in zip(starts,np.r_[starts[1:],STEPS]):
                visit = right[i,:,a:b]
                found = visit.any(-1)
                unresolved += int((~found).sum())
                lags.extend(visit[found].argmax(-1).tolist())
        values[name] = dict(misses=float(by_draw.mean()),by_draw=by_draw.tolist(),
                            first_misses=float((errors*changes[:,None,:]).sum(-1).mean()),
                            switches=float(np.count_nonzero(np.diff(choices,axis=-1),axis=-1).mean()),
                            lag=float(np.mean(lags)) if lags else None,unresolved=unresolved,
                            recovered=len(lags),within100=int((np.array(lags)*7<=100).sum()))
    mixed = (cache["past"][index]!=actual[:,None,:,None]).any(-1)
    errors = cache["miss"][index,actual[:,None,:],actual[:,None,:]]
    values["diagnostic"] = dict(mixed=int(mixed.sum()),mixed_misses=int(errors[mixed].sum()),
                                steady_misses=int(errors[~mixed].sum()),disagree=disagree,
                                comparisons=int(winners.size),ties=ties)
    return values


def comparison(rows):
    trial = np.array(rows["Provisional"]["by_draw"])
    def paired(other):
        delta = np.array(rows[other]["by_draw"])-trial
        return dict(gain=float(delta.mean()),wins=int((delta>0).sum()),
                    ties=int((delta==0).sum()),losses=int((delta<0).sum()))
    return {k:paired(k) for k in ("Supported","Four","Delayed","Suffix","One","Two")}


def run(out):
    with np.load(out/"cache.npz") as f:
        cache = {k:f[k] for k in ("costs","miss","cue","past")}
    results,pairs = {},{}
    for kind in KINDS:
        case = stream(kind,cache)
        save(out/f"{kind}.npz",case)
        rows = results[kind] = stats(case,cache)
        pairs[kind] = comparison(rows)
        print(kind,[rows[k]["misses"] for k in NAMES],pairs[kind]["Supported"],flush=True)
    advance = all(pairs[k]["Supported"]["gain"]>0 and pairs[k]["Four"]["gain"]>0
                  and pairs[k]["Supported"]["wins"]>=.75*DRAWS
                  for k in ("stable_short","rapid_short"))
    archive(out/"summary.json",dict(results=results,pairs=pairs,advance=advance),False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
