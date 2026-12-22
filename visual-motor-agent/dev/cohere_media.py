"""Task 00363. Compare the agreement of refused blocks to the parent key."""
import argparse
from pathlib import Path

import numpy as np

import decoy_media as D
from decoy_inputs import PREFIX, TICKS
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from synapse_media import save
from veto_media import title


def source(t):
    """Thirty-two consecutive 32-frame windows have a union of 63 frames."""
    first = t-62
    if first<=0:
        return "Court + shuffle"
    if t<=PREFIX:
        return "Shuffle"
    return "Shuffle + F" if first<=PREFIX else "F"


def decisions(agreement,required,rejected,split):
    if agreement.ndim!=1 or not agreement.shape==required.shape==rejected.shape==split.shape:
        raise ValueError("Mismatched decision arrays")
    seen = agreement!=-1
    if (not np.isfinite([agreement,required]).all() or (required[~seen]!=-1).any() or
            (agreement[seen]<0).any() or (required[seen]<0).any()):
        raise ValueError("Missing agreement or parent requirement")
    np.testing.assert_array_equal(rejected,seen&(agreement<required))
    np.testing.assert_array_equal(split,seen&~rejected)
    steps = np.flatnonzero(seen)
    if split.sum()>1 or (split.any() and not split[steps[-1]]) or (np.diff(np.r_[-1,steps])<32).any():
        raise ValueError("Invalid nonoverlapping refusal blocks")
    return {int(i+1):(agreement[i],required[i],bool(split[i])) for i in steps}


def read(out,relative,discs,nearby,repack,decoy,arms=("Cede",),ticks=TICKS):
    d = D.read(out,relative,discs,nearby,repack,arms,ticks,number=348,label="Guard")
    np.testing.assert_array_equal(d.frames,np.load(decoy/"frames.npy",mmap_mode="r")[:len(d.frames)])
    d.controls["Shuffle"] = {(t,m):D.score(decoy,t,m) for t in (756,6256) for m in D.N.MODES}
    with np.load(out/"Cede"/"selection.npz") as f:
        d.checks = decisions(f["agreement"],f["required"],f["rejected"],f["split"])
    return d


def gate(d):
    p = Page()
    text = p.text
    title(p,d,"AGREEMENT","32 consecutive refusals per block","Do the rejected observations resemble one another?")
    text(28,108,"Average the 32 unit signatures. Open a slot only if the length of this mean reaches the candidate parent’s.",15,NOTE)
    for x,label in zip((60,221,399,536,681,853),("Tick","Frames used","Block","Parent","Difference","Decision"),strict=True):
        text(x,153,label,14,NOTE,True,"mm")
    for i,(t,(value,limit,passed)) in enumerate(d.checks.items()):
        y = 186+i*29
        if passed or i%2:
            p.box(20,y-13,940,y+13,"#d6eee9" if passed else PALE)
        fields = (f"{t:,}",source(t),f"{value:.5f}",f"{limit:.5f}",f"{value-limit:+.5f}","Open" if passed else "Reject")
        for x,s in zip((60,221,399,536,681,853),fields,strict=True):
            text(x,y,s,15,(GOOD if passed else BAD) if x==853 else INK,passed,"mm")
    text(28,497,D.status(d.tr),16,INK,True)
    text(28,537,"Each block spans 63 frames because the windows overlap. The router sees pixels and prediction errors only.",14,NOTE)
    text(28,575,"Court is Breakout. Shuffle spends the slot at tick 44 without this check. We chose the check after seeing that failure.",14,NOTE)
    return p


def detail(d,t):
    if t not in d.checks:
        return "Every 32 high-error refusals trigger a comparison. A failed block clears the temporary sum."
    value,limit,passed = d.checks[t]
    result = "Open the new slot" if passed else "Reject this block"
    return f"Block {value:.5f}    ·    parent {limit:.5f}    ·    {result}"


def scenes(d):
    times = sorted({*range(1,386,4),*d.checks,256,257,288,384})
    for t in times:
        yield D.event(d,t,detail(d,t)),(2*FPS if t==d.tr.when else FPS) if t in d.checks else 1
    yield gate(d),8*FPS
    yield D.allocation(d),6*FPS
    for t in (256,500,756,TICKS[-1]):
        yield D.forecast(d,t),2*FPS
    yield D.comparisons(d),8*FPS
    yield D.result(d),7*FPS


def render(out,relative,discs,nearby,repack,decoy,arms=("Cede",),ticks=TICKS):
    d = read(out,relative,discs,nearby,repack,decoy,arms,ticks)
    save(out,(gate(d),D.comparisons(d),D.result(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","relative","discs","nearby","repack","decoy"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=["Cede"])
    parser.add_argument("--ticks",nargs="+",type=int,default=TICKS)
    render(**vars(parser.parse_args()))
