"""Task 00433. Replay the width continuations and pair each with its own 100k game."""
import argparse
import json
from pathlib import Path

import numpy as np

from cursor_check import require
import cursorwidth_scores as prior
from deepgrowth_scores import identical, paired
from folio_eval import archive
from ratecontrol_check import manifest, verified

WIDTHS_ARCHIVE = "d40576e07cc5f8edab16eda5d69ea2d62561f0cd2986ae89dacf5dd9b0af3a92"
TICKS = (100000, 125000, 150000, 200000, 250000, 300000, 400000, 500000, 600000,
         750000, 900000, 1000000, 1100000)


def baseline(folder, widths, files, scores, data):
    """Check every archived field before using these resumed trials as paired controls."""
    def source(name):
        return verified(widths, files, f"{folder.name}/{name}")

    for name in ("test_100000.json", "state_100000.json"):
        require(json.loads(source(name).read_text()) == json.loads((folder/name).read_text()),
                f"Changed {folder.name} {name}")
    path = "weights/100000.npy"
    np.testing.assert_array_equal(np.load(source(path), allow_pickle=False),
                                  np.load(folder/path, allow_pickle=False), strict=True)
    with np.load(source("forecasts/100000.npz"), allow_pickle=False) as f:
        identical(dict(f), data)
    require(scores["held"]["hit"] == int((data["hit"][:180, 0] > 0).sum()),
            "Wrong baseline first-click total")


def opening(data):
    """Count first commands on the held starts only. The aligned controls are separate."""
    levels = data["squares"][:180, 0].sum((1, 3, 4), dtype=np.int32)
    choices = levels.argmax(1)
    choices[(levels == levels.max(1, keepdims=True)).sum(1) != 1] = 5
    codes = "UDLRC?"
    np.testing.assert_array_equal(np.frombuffer(codes.encode(), "S1")[choices],
                                  data["actions"][:180, 0], strict=True)
    return dict(zip(codes, np.bincount(choices, minlength=6).tolist(), strict=True))


def summarize(width, ticks, scores, commands):
    hits = {t: scores[str(t)]["held"]["hit"] for t in ticks}
    complete = ticks[-1] == 1100000
    return dict(width=width, parameters=prior.parameters(width), scores=scores, opening=commands,
                first80=next((t for t in ticks if hits[t] >= 144), None),
                strong=hits[1100000] >= 144 if complete else None,
                sustained=min(hits[1000000], hits[1100000]) >= 144 if complete else None,
                failed=all(hits[t] < 18 for t in (900000, 1000000, 1100000)) if complete else None)


def run(out, parent, widths, partial=None):
    files = manifest(widths, WIDTHS_ARCHIVE)
    old = json.loads(verified(widths, files, "summary.json").read_text())
    require(old["number"] == 417 and old["ticks"][-1] == 100000, "Wrong width study")
    fixtures = prior.inputs(parent)
    ticks = [t for t in TICKS if partial is None or t <= partial]
    arms, pairs = {}, {}
    for width in prior.WIDTHS:
        arm = f"W{width}"
        rows, commands, pairs[arm] = {}, {}, {}
        for t in ticks:
            key = str(t)
            scores, data = prior.replay(out/arm, width, t, fixtures)
            hits = data["hit"][:180, 0] > 0
            if t == 100000:
                baseline(out/arm, widths, files, scores, data)
                require(scores == old["arms"][arm]["scores"][key], f"Changed {arm} baseline")
                original = hits
            counts = paired(original, hits)
            require(counts["both"]+counts["gained"] == scores["held"]["hit"] and
                    counts["both"]+counts["lost"] == int(original.sum()),
                    f"Wrong paired counts at {arm} {t}")
            rows[key], commands[key], pairs[arm][key] = scores, opening(data), counts
            if partial is None:
                print(arm, t, "verified first and both", scores["held"]["hit"],
                      scores["held"]["second"], flush=True)
        arms[arm] = summarize(width, ticks, rows, commands)
    result = dict(number=418, ticks=ticks, arms=arms, paired=pairs)
    if partial is not None:
        print(json.dumps(result, allow_nan=False))
    else:
        archive(out/"summary.json", result, False)
        print("Verified 78 cursor tests. Smallest tested width at 80% at 1.1M:",
              min((a["width"] for a in arms.values() if a["strong"]), default=None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "widths"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--partial", type=int, choices=TICKS,
                        help="Print JSON through this cumulative checkpoint, without writing files.")
    run(**vars(parser.parse_args()))
