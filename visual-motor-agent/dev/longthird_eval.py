"""Task 00417. Score the open probes across a million ticks and verify the pixels."""
import argparse
from pathlib import Path

from newcomer_eval import run
from longthird import NAMES, SAVES


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    run(**vars(parser.parse_args()), bank=None, names=NAMES, saves=SAVES)
