"""Open A, D and Discs scoring for task 00275 and its follow-up trials.

Times count new D ticks. A and D use all +7 cells, while the joint score
uses only cells on which the two correct answers differ. All rates in pct
are on a 0–100 scale. Decisions use unrounded values.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import cross_discs
import cross_scores as C
from folio_eval import archive, decode
from shift_scores import counts


SAVES = (0, 500, 3000, 6000, 12000, 24000)
CONFIRM = 48000


def percentages(pairs, food):
    all_cells, different = pairs["all"], pairs["disagree"]
    if all_cells["total"] != 14336 or different["total"] != 13349 or food["n"] != 2048:
        raise ValueError("Wrong open exam denominators")
    return dict(A=100*all_cells["A"]/all_cells["total"],
                D=100*all_cells["D"]/all_cells["total"],
                Discs=100*food["hits"]/food["n"], joint=100*different["both"]/different["total"])


def score(path, targets):
    """Read the two glyph views and one image per +8 Discs forecast on CPU."""
    row, answers, expected = {}, {}, {}
    with np.load(path, allow_pickle=False) as data:
        for key in ("A", "D"):
            pages = data[key]
            if pages.dtype != np.uint8 or pages.shape != (7, 128, 64, 64):
                raise ValueError(f"Invalid +7 {key} images in {path}")
            controls = targets[key][1]
            expected[key] = controls["correct"]
            answers[key] = decode(pages, np.broadcast_to(np.arange(16), (7, 128, 16)))
            row[key] = counts(expected[key], *answers[key], controls["copy"], controls["opposite"])
        images = data["Discs"]
    if images.dtype != np.uint8 or images.shape != (1024, 64, 64):
        raise ValueError(f"Invalid +8 Discs images in {path}")
    # cross_discs.score only reads the last frame. This view adds no copies.
    row["Discs"] = cross_discs.score(np.broadcast_to(images[:, None], (1024, 8, 64, 64)))
    row["pairs"] = C.paired(answers["A"], answers["D"], expected["A"], expected["D"])
    row["pct"] = percentages(row["pairs"], row["Discs"]["food"])
    return row


def passes(row):
    p = row["pct"]
    return bool(p["joint"] >= 60 and p["D"] >= 80 and p["Discs"] >= 45)


def continue_trial(rows):
    """An early pass followed by a dip still earns the confirmation run."""
    return any(0 < int(t) <= SAVES[-1] and passes(row) for t, row in rows.items())


def gentle(baseline, times):
    """Compare with the stored vm-00253 Gentle counts only at shared times."""
    arm = json.loads((baseline/"summary.json").read_text())["arms"]["Gentle"]
    result = {}
    for t in times:
        if t not in arm["saves"]:
            continue
        saved = arm["checkpoints"][str(t)]
        food = arm["results"]["Discs"][f"forecast_{t}"]["food"]
        pct = percentages(saved["pairs"], food)
        if any(pct[k] != saved["pct"][k] for k in ("A", "D", "Discs")):
            raise ValueError(f"Changed Gentle scores at {t}")
        result[str(t)] = pct
    return result


def tables(out, baseline):
    folder = out/"Run"
    times = json.loads((folder/"info.json").read_text())["saves"]
    if (any(type(t) is not int for t in times)
            or tuple(times) not in (SAVES, (*SAVES, CONFIRM))):
        raise ValueError("Unexpected trial checkpoints")
    targets = C.targets()
    rows = {}
    for t in times:
        row = score(folder/f"{t}.npz", targets)
        rows[str(t)] = row
        print(t, row["pct"], "pass", passes(row), flush=True)
    if continue_trial(rows) != (CONFIRM in times):
        raise ValueError("Confirmation checkpoint disagrees with the 24k decision")
    first = next((t for t in times if t > 0 and passes(rows[str(t)])), None)
    confirmed = CONFIRM in times and passes(rows[str(SAVES[-1])]) and passes(rows[str(CONFIRM)])
    report = dict(rows=rows, baseline=gentle(baseline, times), first_pass=first, confirmed=confirmed)
    archive(out/"summary.json", report, False)
    print("First pass", first, "confirmed", confirmed, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    tables(**vars(parser.parse_args()))
