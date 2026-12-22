"""Task 00369. Evaluate live and committed predictions on the unchanged boards."""
import argparse
from pathlib import Path

from resident_eval import evaluate
ARMS = ("Quarter",)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","letter"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--ticks",type=int,nargs="+",required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    evaluate(**vars(p.parse_args()))
