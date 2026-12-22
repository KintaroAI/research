"""Task 00366. Resolve the number of specialists at each readout."""
import argparse
from pathlib import Path

from shuffles_eval import evaluate


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","letter"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--ticks",type=int,nargs="+",required=True)
    evaluate(arms=("Journey",),**vars(p.parse_args()))
