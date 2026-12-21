"""Task 00239. Exploratory counts on the first eight matched target positions."""
import argparse
import json
from pathlib import Path

import numpy as np

from folio_data import ARMS, SAVES, exam
from printed_read import read
from world.printed_world import ALPHABET, BACKGROUND, BLANK, corpus, glyphs


def summary(out, path):
    train = corpus("train", path)
    freq = np.bincount(train, minlength=BLANK)
    # For a constant image and plain pixel MSE the per-pixel optimum is the mean.
    mean = np.average(glyphs(16), axis=0, weights=freq)
    image = np.full((1, 64, 64), BACKGROUND, np.uint8)
    image[0, :16, :16] = np.rint(mean).astype(np.uint8)
    ids, clear = read(image, np.array([0]), 16)
    names = list(ALPHABET) + ["blank"]
    result = dict(mean_glyph=names[ids.item()], mean_clear=clear.item())
    for arm in ARMS:
        truth = exam(arm, path)["truth"].reshape(512, -1)[:, :8]
        result[arm] = {}
        for tick in SAVES:
            pred, flags = (np.load(out/arm/f"forecast_{tick}_{k}.npy", allow_pickle=False)
                           .reshape(512, -1)[:, :8] for k in ("ids", "clear"))
            counts = np.bincount(pred.ravel(), minlength=BLANK+1)
            mode = counts.argmax()
            result[arm][str(tick)] = dict(
                mode=names[mode], frequency=int(counts[mode]), total=pred.size,
                clear_mode=int(((pred == mode) & flags).sum()), truth_mode=int((truth == mode).sum()),
                hits_from_mode=int(((pred == mode) & (truth == mode)).sum()),
                histogram=dict(zip(names, counts.tolist())))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summary(args.out, args.corpus), indent=2))
