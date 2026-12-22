"""Task 00285. Read-only CPU recount and comparison with the calibrated predictor."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from loop_audit import GAPS, VIEWS
from priming_audit import read, recount, require
from reserve_audit import read_pages
from world.printed_glyphs import ALPHABET


SHAPES = VIEWS | {"S": (1536,)}
SAVES = (0, 500, 3000, 6000, 12000, 24000, 36000, 48000, 63000)
ROWS = {f"{a}_{t}": t for t in SAVES for a in ("Learned", "Retrieved")}
SLOTS = (-1, 0, 3)


def answers(history, key):
    """Reconstruct the rule from the actual opening and the signed a–d cue step."""
    marker, positive, negative = {"R": "emn", "N": "fnm", "S": "gop"}[key]
    require((read(history[:, 0]) == ALPHABET.index(marker)).all()
            and np.all(history[:, :4] == history[:, :1]), f"{key} wrong marker")
    u, v = (read(history[:, j]).astype(int)-ALPHABET.index("a") for j in (4, 8))
    step = (v-u) % 4
    require(np.all((0 <= u) & (u < 4) & (0 <= v) & (v < 4) & (step % 2 == 1)),
            f"{key} invalid cues")
    require(np.array_equal(u[::2], v[1::2]) and np.array_equal(u[1::2], v[::2])
            and np.array_equal(history[::2, 12:], history[1::2, 12:]), f"{key} invalid ordering")
    return np.where(step == 1, ALPHABET.index(positive), ALPHABET.index(negative))


def inputs(source):
    import stream_data

    published = json.loads((source/"manifest.json").read_text())
    labels, tails = {}, {}
    for key, shape in SHAPES.items():
        digest, remainder = hashlib.sha256(), hashlib.sha256()
        rows, pieces = 0, []
        for history, future in stream_data.test(key):
            digest.update(np.ascontiguousarray(history))
            if key != "Discs":
                pieces.append(read(future[:, 6]))
            if key in ("R", "N", "S"):
                require(history.shape[1] == 4*(3+GAPS[rows//256]), f"{key} delay order")
                require(np.array_equal(answers(history, key), pieces[-1]), f"{key} wrong targets")
                remainder.update(np.ascontiguousarray(history[:, 4:]))
            rows += len(history)
        require(rows == shape[0], f"{key} row count")
        if key in VIEWS:
            require(published["test_"+key] == dict(n=rows, sha256=digest.hexdigest()),
                    f"Changed vm-00266 test {key}")
        if pieces:
            labels[key] = np.concatenate(pieces)
        if key in ("R", "N", "S"):
            tails[key] = remainder.digest()
    require(tails["R"] == tails["N"] == tails["S"], "Different histories after the opening")
    print("Matched all original tests and all three sets of cues and distractors.", flush=True)
    return labels


def scores(pages, labels):
    result = recount(pages, [labels[k] for k in ("A", "D", "O")])
    hits = {}
    for key in ("R", "N", "S"):
        correct = read(pages[key]) == labels[key]
        hits[key] = correct.reshape(len(GAPS), 128, 2, 16).all(axis=2)
    hits["both"] = np.logical_and(hits["R"], hits["N"])
    hits["all"] = np.logical_and(hits["both"], hits["S"])

    def fill(row, index):
        for key, mask in hits.items():
            values = mask[index]
            count = int(values.sum())
            row[key] = 100*count/values.size
            row["counts"][key] = dict(hits=count, n=values.size)
        return row

    fill(result, slice(None))
    result["gaps"] = {str(g): fill({"counts": {}}, i) for i, g in enumerate(GAPS)}
    return result


def load_pages(out, name):
    with np.load(out/"pages"/(name+".npz"), allow_pickle=False) as archive:
        pages = dict(archive)
    require(set(pages) == set(SHAPES), f"{name} forecast fields")
    for key, shape in SHAPES.items():
        x = pages[key]
        require(x.dtype == np.uint8 and x.shape == (*shape, 64, 64), f"{name} {key} shape")
    return pages


def routing(mask, tick, pages, original):
    """Report wrong selections without hiding negative results from a failed recruitment."""
    sizes = [shape[0] for shape in SHAPES.values()]
    require(mask.dtype == np.int8 and mask.shape == (sum(sizes),)
            and np.isin(mask, SLOTS).all(), "Invalid slot vector")
    require(tick or (mask == -1).all(), "Non-default route at zero")
    expected = {"N": 0, "S": 3} if tick >= 3000 else {}
    hist, wrong, changed = {}, {}, {}
    for key, decisions in zip(SHAPES, np.split(mask, np.cumsum(sizes)[:-1]), strict=True):
        hist[key] = tuple(int((decisions == slot).sum()) for slot in SLOTS)
        wrong[key] = int((decisions != expected.get(key, -1)).sum())
        diff = (pages[key] != original[key]).reshape(len(decisions), -1).any(1)
        require(not diff[decisions == -1].any(), f"{key} default pixels changed")
        if key not in ("N", "S"):
            changed[key] = int(diff.sum())
    return hist, wrong, changed


def accurate(row):
    """Accuracy component only. Recruitment and live return decisions are separate."""
    def enough(score, pct):
        item = score["counts"]["all"]
        return 100*item["hits"] >= pct*item["n"]

    return enough(row, 95) and all(enough(row["gaps"][g], 90) for g in ("12", "16"))


def forecasts(out, source, labels):
    summary = json.loads((out/"summary.json").read_text())
    with np.load(out/"routes.npz", allow_pickle=False) as saved:
        masks = dict(saved)
    require(set(summary) == set(masks) == set(ROWS) == {p.stem for p in (out/"pages").glob("*.npz")},
            "Missing or unexpected forecasts")
    original = read_pages(source, "Budget")
    # The original study had no S. The two pre-recruitment forecasts must agree.
    original["S"] = load_pages(out, "Learned_0")["S"]

    def check(name):
        pages = load_pages(out, name)
        result = routing(masks[name], ROWS[name], pages, original)
        require(scores(pages, labels) == summary[name], f"{name} score mismatch")
        return result

    print("Routes per task in slot order", SLOTS, flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name, (hist, wrong, changed) in zip(ROWS, pool.map(check, ROWS), strict=True):
            print(name, hist, "unexpected routes", wrong, "changed old windows", changed, flush=True)
    for arm in ("Learned", "Retrieved"):
        passes = [t for t in SAVES if accurate(summary[f"{arm}_{t}"])]
        print(arm, "open accuracy passes", passes, flush=True)


def audit(out, source):
    forecasts(out, source, inputs(source))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "source"):
        parser.add_argument("--"+key, type=Path, required=True)
    audit(**vars(parser.parse_args()))
