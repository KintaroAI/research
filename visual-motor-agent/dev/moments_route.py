"""Task 00361. Reuse the identical assignment record of the acquisition control."""
import argparse
from pathlib import Path
import shutil

from absence_inputs import verify

ARMS = ("Clock","Scale")
PLAN = "9e3e5b864f1a1153ee544af7d9ab0309af4a0301366e59414dca6e29a71b2da2"


def route(out,inherit,arms):
    source = verify(inherit/"Full/selection.npz",PLAN)
    for a in arms:
        (out/a).mkdir(parents=True)
        shutil.copyfile(source,out/a/"selection.npz")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","inherit"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    route(**vars(p.parse_args()))
