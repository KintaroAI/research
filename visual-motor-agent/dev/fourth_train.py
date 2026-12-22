"""Task 00334. Extend the paused vm-00317 run with no additional slots."""
import argparse
from pathlib import Path

import torch

from absence_train import train
import fourth_inputs


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","start"):
        p.add_argument("--"+k,type=Path,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(p.parse_args()),arm="Steady",run=fourth_inputs,resume=240000)
