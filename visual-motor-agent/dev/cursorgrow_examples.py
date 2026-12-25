"""Task 00450. Generate the second half in sequence, including the original episode boundary."""
import argparse
from pathlib import Path

import numpy as np

from challenge_bank import archive as arrays
from cursorgrow import END, PARENT, SEED, START
from cursorpractice_train import placements
from cursorstretch_examples import validate
import cursor_world as cursor
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_world as squares


def prepare(out, parent):
    files = manifest(parent, PARENT)
    teach = cursor.demonstrations(END, SEED)
    blocks = placements(teach)
    lights = squares.lights(END, squares.LIGHT_SEED)
    validate(teach[:START], blocks[:START], lights[:START])
    with np.load(verified(parent, files, "demos.npz"), allow_pickle=False) as old:
        for k, x in (("teach", teach), ("blocks", blocks)):
            np.testing.assert_array_equal(old[k], x[:START], strict=True)
            require(not np.array_equal(x[:START], x[START:]), "Repeated demonstration history")
    out.mkdir(exist_ok=True, parents=True)
    require(not (out/"demos.npz").exists(), "Use a fresh output folder")
    arrays(out/"demos.npz", teach=teach, blocks=blocks)
    print("Matched", START, "demonstrations and lighting. New clicks",
          np.count_nonzero(teach[START:, 1] != teach[START:, 2]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent"):
        parser.add_argument("--"+key, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
