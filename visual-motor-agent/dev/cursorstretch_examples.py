"""Task 00447. Extend the original seeded demonstrations without looping or resetting them."""
import argparse
import json
from pathlib import Path

import numpy as np

from challenge_bank import archive as arrays
from cursor_train import digest, windows
import cursor_world as cursor
from cursorcold_train import pack
from cursorpractice_train import placements, render
from cursorstretch import END, PRACTICE, START
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_world as squares

SEED = 42202
EXPECTED = dict(teach="efa10353b5207539d3ea54f14be9e6d694dcb75cb3a111ab833adc40b2881852",
                blocks="4cd500457d78dcc9e3ad46241d1e416f9ca8c406e4bdd6c4b9d88563dcc92bd3",
                lights="f617f4274187926c2a0dc1fad878f0a3e706d69fad5b84ed72f4b5656a98307a")


def validate(teach, blocks, lights):
    result = dict(teach=digest(teach), blocks=digest(blocks), lights=digest(lights))
    require(result == EXPECTED, "Wrong extension of the demonstration stream")
    hit = teach[:, 1] != teach[:, 2]
    require(np.array_equal(hit, teach[:, 0] == teach[:, 1]) and
            not any(hit[t-3:t].any() for t in (START, END)), "Unfinished hit discount")
    return hit


def prepare(out, practice):
    require(not (out/"demos.npz").exists(), "Use a fresh output folder")
    files = manifest(practice, PRACTICE)
    teach = cursor.demonstrations(END, SEED)
    blocks = placements(teach)
    lights = squares.lights(END, squares.LIGHT_SEED)
    hit = validate(teach, blocks, lights)
    with np.load(verified(practice, files, "practice/demos.npz"), allow_pickle=False) as old:
        for k, data in (("teach", teach), ("blocks", blocks)):
            np.testing.assert_array_equal(old[k], data[:START], strict=True)
    info = json.loads(verified(practice, files, "practice/info.json").read_text())
    clips, ids = render(teach[:START], blocks[:START], windows(teach[:START]), lights[:START])
    require(all(info[k] == digest(v) for k, v in
                (("clips", clips), ("ids", ids), ("lights", lights[:START]))), "Changed prefix")
    out.mkdir(parents=True, exist_ok=True)
    arrays(out/"demos.npz", teach=teach, blocks=blocks)
    print("Matched boards, commands, light patterns and histories of", START,
          "demonstrations. Clicks through", END, int(hit.sum()), flush=True)


def batch(teach, blocks, lights, lo, hi):
    """Render a bounded slice, carrying the actual episode history over a cut."""
    first = lo
    while first > 0 and not teach[first, 3]:
        first -= 1
    span = slice(first, hi)
    clips, ids = render(teach[span], blocks[span], windows(teach[span]), lights[span])
    frames, positions = pack(clips, ids)
    return frames, positions[lo-first:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "practice"):
        parser.add_argument("--"+flag, type=Path, required=True)
    prepare(**vars(parser.parse_args()))
