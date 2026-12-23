"""Task 00396. Change only the stream in vm-00377."""
from pathlib import Path
import sys

from liveagain import FRAMES, SEED
import livefive
from liveonce import (ARMS, FULL, MEDIA_RULE, Router, SAVES, STRIDE, compare, decisions, load_weights)


def audit(out, vision, discs, prior, workers, replay, number):
    import livefive_check
    livefive_check.audit(out, vision, discs, prior, workers, replay, number, seed=321, policy=decisions)


if __name__ == "__main__":
    if sys.argv[1:2] == ["compare"]:
        compare(*map(Path, sys.argv[2:]))
    else:
        livefive.main(sys.modules[__name__], 381)
