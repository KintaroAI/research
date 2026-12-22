"""Task 00364. Reuse the same six-world reader for both rates."""
import argparse
from pathlib import Path

from resident_eval import evaluate
from uneven_route import ARMS


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","letter"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--ticks",type=int,nargs="+",required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    evaluate(**vars(p.parse_args()))
