"""Task 00292. Independent accounting of resolved attempts and switches on these streams."""
import argparse
import json
from pathlib import Path

import numpy as np

from persistence_data import PERIOD,ROWS
from priming_audit import require


def events(row):
    rule = row["truth"].astype(int)
    starts = np.flatnonzero(np.diff(rule,prepend=1))
    bad = row["noise"]
    edges = np.diff(bad.astype(int),prepend=0,append=0)
    a,b = (np.flatnonzero(edges == j) for j in (1,-1))
    require(len(a)==96 and len(starts)==52 and np.isin(b-a,[2,3]).all(),"Incorrect interruptions")
    require(all(not bad[i-8:i].any() and not bad[j:j+8].any() for i,j in zip(a,b,strict=True)),
            "Overlapping bursts")
    for lo in range(0,len(rule),PERIOD):
        sl = slice(lo,lo+PERIOD)
        fast = bool(row["rapid"][lo])
        require((row["rapid"][sl] == fast).all() and (not lo or fast != row["rapid"][lo-1]),
                "Period order")
        require(np.isin(starts,np.arange(lo,lo+PERIOD)).sum() == (24 if fast else 2)
                and rule[sl].sum() == PERIOD//2,"Unbalanced visits")
        require(bad[sl].sum() == 60 and ((a>=lo) & (a<lo+PERIOD)).sum() == 24,"Unequal noise")
    for k in (0,1):
        ids = row["index"][rule==k]
        require(np.array_equal(np.sort(ids),np.arange(ROWS)) and (ids[::2]+1 == ids[1::2]).all()
                and (ids[::2]%2 == 0).all(),"Incomplete or broken pairs")
    require(((starts%2)==0).all(),"Broken cue pair")
    require(row["right"].sum()==row["shuffled"].sum(),"Unpaired strips")
    times = np.sort(np.r_[starts,a])
    require((np.diff(np.r_[times,len(rule)]) >= 8).all(),"Events too close")
    for i in starts:
        require(not bad[max(0,i-8):i+8].any(),"Corruption at change")
    # A two-win run resolves four observations from its start. Scores become
    # usable only for subsequent forecasts, never to decide the current run.
    outcomes = np.isin(times,starts)
    counts = np.convolve(outcomes.astype(int),np.ones(8,int))[:len(times)]
    past = np.searchsorted(times+4,np.arange(len(rule)),side="right")
    return np.r_[0,counts][past],starts,a,b


def check(out):
    with np.load(out/"stream.npz") as d, np.load(out/"paths.npz") as p:
        data,paths = dict(d),dict(p)
    rows = json.loads((out/"draws.json").read_text())
    require(len(rows)==len(data["index"])==128,"Unexpected number of draws")
    for i,score in enumerate(rows):
        row = {k:v[i] for k,v in data.items()}
        count,changes,starts,ends = events(row)
        truth = row["truth"].astype(int)
        for j,name in enumerate(("Four","Two","Three","One","Plain2","Plain3",
                                 "Adaptive","Shuffled","Informed")):
            if name in ("Adaptive","Shuffled"):
                require(np.array_equal(count,paths["count"][i,j]),"Incorrect evidence history")
            bits = row["shuffled" if name=="Shuffled" else "right"]
            def wait(t,challenger):
                if name in ("One","Plain2","Plain3","Four"):
                    return dict(One=1,Plain2=2,Plain3=3,Four=4)[name]
                width = 3 if name=="Three" else 2
                allowed = (name in ("Two","Three") or
                           (row["rapid"][t] if name=="Informed" else count[t]>=3))
                return width if allowed and (bits[t:t+width]==challenger).all() else 4
            wrong = np.zeros(len(truth),bool)
            false = 0
            for change in changes:
                wrong[change:change+wait(change,truth[change])] = True
            for start,end in zip(starts,ends,strict=True):
                delay = wait(start,1-truth[start])
                if delay <= end-start:
                    false += 1
                    wrong[start+delay:end+wait(end,truth[end])] = True
            expected = truth ^ wrong
            np.testing.assert_array_equal(expected,paths["route"][i,j])
            np.testing.assert_array_equal(np.r_[expected[1:],1],paths["after"][i,j])
            m = score["all"][name]
            require((m["errors"],m["false"],m["frames"]) ==
                    (16*wrong.sum(),false,row["duration"][wrong].sum()), "Prediction cost")
    print("Reconstructed",paths["route"].size,"choices from isolated events and elapsed times")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    check(**vars(parser.parse_args()))
