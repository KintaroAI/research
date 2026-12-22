"""Task 00317. Transfer the same writer preferences to a different order and motion seed."""
import argparse
from pathlib import Path

import torch

import assignment_train as base
import surprise_train as stream

ARMS = ("Three","Quarter","Half")
SAVES = stream.SAVES


def train(out,arm,vision,discs,tape):
    stream.check_inputs()
    frames = stream.recording(tape)
    base.fit(out,arm,vision,discs,frames,stream.TAPE,stream.VISITS,SAVES,motion_seed=2)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","tape"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()))
