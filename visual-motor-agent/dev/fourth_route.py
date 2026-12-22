"""Task 00334. Use the same writer as vm-00318 and read Breakout histories."""
import argparse
from pathlib import Path

from competition_route import route
from fourth_eval import visible


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","start","parent","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    route(**vars(p.parse_args()),world="Breakout",visible=visible)
