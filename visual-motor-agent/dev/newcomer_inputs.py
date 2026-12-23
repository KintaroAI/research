"""Task 00415. A new ten-cycle continuation in the same three environments."""
import argparse
from pathlib import Path

from tencontest_inputs import prepare

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args().out, visits_count=30, seed=415, first=20000,
            previous=range(10000, 10664))
