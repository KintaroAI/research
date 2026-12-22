"""Task 00331. Apply the same frozen open lookup to each series of checkpoints."""
import argparse
from pathlib import Path

from ongoing_eval import evaluate
from second_stream_train import ARMS


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--only",required=True,choices=("eval","score"))
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--arm",choices=ARMS,required=True)
    evaluate(**vars(p.parse_args()))
