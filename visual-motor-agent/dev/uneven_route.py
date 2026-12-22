"""Task 00364. The two rates both use the Replace writer schedule."""
import argparse
from pathlib import Path

import resident_route

ARMS = ("Standard","Quarter")


def route(out,repack,parent,cal,arms,end):
    # Only Parked restricts training in resident_route. Neither policy here
    # limits eligibility to the two specialists which have saved moments.
    if tuple(arms)!=ARMS:
        raise ValueError("Expected Standard and Quarter")
    resident_route.route(out,repack,parent,cal,arms,end)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","repack","parent","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    route(**vars(p.parse_args()))
