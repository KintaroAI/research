"""Supplement to task 00417. Look for faint shifts in saved open A forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np

from folio_check import BLANK, LETTERS, require
from folio_eval import decode
from longthird import NAMES, SAVES
from shift_scores import targets


def rotations(cost, last):
    """Whole-board error for each cyclic permutation of the 16 observed letters."""
    return np.stack([np.take_along_axis(cost, np.roll(last, k, axis=1)[..., None], axis=2)
                     .sum((1, 2)) for k in range(16)], axis=1)


def measure(pixels, last, correct):
    """The restricted board comparison does not replace ordinary letter accuracy."""
    size = len(pixels)
    require(pixels.shape == (size, 64, 64) and pixels.dtype == np.uint8, "Bad prediction")
    require(np.array_equal(correct, np.roll(last, 1, axis=1)), "Expected rule A")
    values = pixels.reshape(size, 4, 16, 4, 16).transpose(0, 1, 3, 2, 4).reshape(-1, 256)
    values = values.astype(np.int32)
    font = LETTERS.reshape(-1, 256).astype(np.int32)
    cost = ((values*values).sum(1)[:, None]+(font*font).sum(1)
            - 2*np.einsum("it,jt->ij", values, font)).reshape(size, 16, -1)
    idx = cost.argmin(2)
    tied = (cost == cost.min(2, keepdims=True)).sum(2) > 1
    idx[tied] = BLANK
    cells = np.broadcast_to(np.arange(16), (size, 1, 16))
    read = decode(pixels[:, None], cells)[0][:, 0]
    np.testing.assert_array_equal(read, idx)
    errors = rotations(cost, last)
    wins = errors == errors.min(1, keepdims=True)
    unique = wins.sum(1) == 1
    shifts = wins[unique].sum(0)
    return dict(cells=int(idx.size), correct=int((idx == correct).sum()),
                copy=int((idx == last).sum()), blank=int(((idx == BLANK) & ~tied).sum()),
                tied=int(tied.sum()), boards=size, nearest_shift=shifts.tolist(),
                board_ties=int((~unique).sum()))


def run(out):
    folder = out/"Mixed"
    refs = targets("right")[1]
    last, correct = (refs[k].reshape(-1, 16) for k in ("copy", "correct"))
    answers = {}
    for tick in SAVES:
        keys = json.loads((folder/f"state_{tick}.json").read_text())["weights"]
        tests = json.loads((folder/f"test_{tick}.json").read_text())["forced"]
        answers[tick] = {}
        for name, key, test in zip(NAMES, keys, tests, strict=True):
            with np.load(folder/"forecasts"/f"{key}.npz", allow_pickle=False) as f:
                row = measure(f["A_pixels"], last, correct)
            require(row["correct"] == test["counts"]["A"]["hits"], "Open letter recount")
            answers[tick][name] = row
        print("Checked", tick, flush=True)
    with (out/"shifts.json").open("x") as f:
        json.dump(answers, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
