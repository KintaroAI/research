"""Task 00293. Reconstruct the tentative paths directly from runs of feedback winners."""
import argparse
import json
from pathlib import Path

import numpy as np

from priming_audit import require
from provisional_run import CONDITIONS, DRAWS, NAMES, ROWS
from provisional_scores import read


def reconstruct(shown,cues):
    starts = np.flatnonzero(np.r_[True,shown[1:]!=shown[:-1]])
    ends = np.r_[starts[1:],len(shown)]
    trusted = 1
    four,two,temp = np.empty((3,len(shown)),np.uint8)
    fast = 1
    for a,b in zip(starts,ends,strict=True):
        winner = int(shown[a])
        four[a:b] = temp[a:b] = trusted
        two[a:b] = fast
        supported = (b-a >= 2 and cues[a] == winner and cues[a+1] == winner)
        if supported or b-a >= 4:
            fast = winner
            two[a+(1 if supported else 3):b] = winner
        if supported:
            temp[a+1:b] = winner
        if b-a >= 4:
            trusted = winner
            four[a+3:b] = temp[a+3:b] = winner
    return four,two,temp


def check(out):
    fresh,_ = read(out,"fresh")
    for name in CONDITIONS:
        stream,p = read(out,name)
        if name in ("cross","long"):
            for k in stream:
                if k!="noise":
                    np.testing.assert_array_equal(stream[k],fresh[k])
        rows = json.loads((out/name/"draws.json").read_text())
        require(len(rows)==DRAWS,"Missing trials")
        require((p["route"][:,:,0]==1).all(),"Unexpected start")
        np.testing.assert_array_equal(p["route"][:,:,1:],p["after"][:,:,:-1])
        for i,r in enumerate(rows):
            actual = stream["truth"][i]
            bad = stream["noise"][i]
            shown = actual ^ bad
            edges = np.diff(bad.astype(int),prepend=0,append=0)
            a,b = (np.flatnonzero(edges==v) for v in (1,-1))
            sizes = [4,5] if name=="long" else [2,3]
            require(np.array_equal(np.sort(b-a),np.repeat(sizes,48)),"Burst count or size changed")
            if name=="long":
                np.testing.assert_array_equal(bad,fresh["noise"][i] | np.roll(fresh["noise"][i],1)
                                              | np.roll(fresh["noise"][i],2))
            for rule in (0,1):
                np.testing.assert_array_equal(np.sort(stream["index"][i,actual==rule]),np.arange(ROWS))
            ref = reconstruct(shown,stream["right"][i])
            np.testing.assert_array_equal(p["after"][i,[0,1,4]],np.stack(ref))
            np.testing.assert_array_equal(p["after"][i,5],reconstruct(shown,stream["shuffled"][i])[2])
            if name=="long":
                np.testing.assert_array_equal(p["route"][i,1],p["route"][i,4])
            for j,arm in enumerate(NAMES):
                wrong = p["route"][i,j]!=actual
                require(16*wrong.sum()==r[arm]["errors"] and
                        stream["duration"][i,wrong].sum()==r[arm]["frames"],"Score discrepancy")
        print(name,"matched reconstructed paths, costs and paired schedules")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    check(p.parse_args().out)
