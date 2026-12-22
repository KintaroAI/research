"""Score a supplied schedule of open reads, including the first two returns."""
import argparse
from pathlib import Path

from priming_audit import require
import return_inputs as I
import synapse_eval as E


def evaluate(out,letter,vision,discs,workers,arms,ticks):
    require(len(set(arms))==len(arms) and ticks==sorted(set(ticks)) and
            workers>0 and all(t in I.SAVES for t in ticks),"Bad open reading schedule")
    for arm in arms:
        require((out/arm/"selection.npz").is_file(),"Attempted fallback to an old route")
    ids,unique,records = E.inventory(out,letter,arms,ticks)
    E.forecasts(out,vision,discs,ids,unique)
    E.score(out,unique,records,workers)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","letter"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--arms",nargs="+",required=True)
    p.add_argument("--ticks",type=int,nargs="+",required=True)
    evaluate(**vars(p.parse_args()))
