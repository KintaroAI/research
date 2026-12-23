"""Task 00416. Compare the new entrant to both branches before and after Breakout."""
import argparse
from pathlib import Path

from newcomer_eval import run
from thirdworld import NAMES, SAVES


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    run(**vars(parser.parse_args()), bank=None, names=NAMES, saves=SAVES)
