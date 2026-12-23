"""Task 00406. Independent CPU recount from unaggregated open forecasts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re

import numpy as np

import cross_check
from folio_check import read_pixels, require
import fourth_check
import shift_check
import wm_measures


TICKS = tuple(t*1000 for t in (0, 6, 30, 60, 120, 240, 480, 720, 820, 850, 880, 910, 940, 970, 1000))
SIZES = {"A": 896, "Discs": 1024, "Breakout": 1024}
OBJECTS = {"food": "Discs", "poison": "Discs", "ball": "Breakout", "paddle": "Breakout"}


def questions():
    """Rebuild the last observed frame and the +7 letter or +8 object target separately."""
    history, future, *_ = cross_check.letters("A")
    target = {"A": shift_check.IDS[future[:, :, 6]].reshape(896, 16)}
    copied = {"A": shift_check.pixels(history[:, :, -1].reshape(896, 16))}
    last, objects = [], []
    for exam in cross_check.recordings():
        e, t = exam.regular()
        last.append(exam.frames[e, t])
        objects.append(exam.things(e, t+8))
    copied["Discs"], target["Discs"] = np.concatenate(last), objects
    court, target["Breakout"] = fourth_check.open_cases()
    copied["Breakout"] = court[:, -1].copy()
    return target, copied


def decode(pixels, target):
    """Return per-question counts. Use integer template SSE and direct target masks."""
    cells = np.broadcast_to(np.arange(16), (896, 1, 16))
    letters, _ = read_pixels(pixels["A"][:, None], cells)
    result = {"A": (letters[:, 0] == target["A"]).sum(1)}
    for k in OBJECTS:
        result[k] = np.zeros((1024, 3), np.int64)
    for world in ("Discs", "Breakout"):
        for i, (images, things) in enumerate(zip(np.split(pixels[world], 4), target[world],
                                                 strict=True)):
            for obj in things:
                kind = obj["kind"]
                require(OBJECTS[kind] == world, "Wrong open object")
                displacement, gain = wm_measures.locate(images, obj)
                result[kind][256*i:256*(i+1)] += fourth_check.flags_for(
                    obj["ok"], displacement, gain)
    return result


def score(rows):
    counts = {"A": {"n": 14336, "hits": int(rows["A"].sum())}}
    for k in OBJECTS:
        n, hits, misses = map(int, rows[k].sum(0))
        require(n == {"ball": 1005, "paddle": 1024}.get(k, 2048) and hits+misses <= n,
                f"Invalid {k} counts")
        counts[k] = dict(n=n, hits=hits, misses=misses)
    return dict(counts=counts, pct={k: 100*v["hits"]/v["n"] for k, v in counts.items()})


def routed(losses, decoded):
    """Take a strict improvement in index order and then gather decoded rows."""
    choices, selected = {}, {}
    for world, n in SIZES.items():
        winner = np.zeros(n, np.int64)
        best = losses[0][world].copy()
        for i in range(1, 10):
            err = losses[i][world]
            better = err < best
            winner[better], best[better] = i, err[better]
        choices[world] = [int((winner == i).sum()) for i in range(10)]
        for k, w in {"A": "A", **OBJECTS}.items():
            if w == world:
                selected[k] = np.stack([a[k] for a in decoded])[winner, np.arange(n)]
    return dict(**score(selected), choice=choices)


def combine(left, right):
    """Half of an odd sum rounds up exactly when its floor is odd."""
    total = left.astype(np.uint16)+right
    return ((total >> 1)+((total & 3) == 3)).astype(np.uint8)


def read(path):
    loss, pictures = {}, {}
    with np.load(path, allow_pickle=False) as f:
        require(set(f) == {w+x for w in SIZES for x in ("_pixels", "_loss")}, "Wrong fields")
        for w, n in SIZES.items():
            x, y = f[w+"_loss"], f[w+"_pixels"]
            require(x.shape == (n,) and x.dtype == np.float32 and np.isfinite(x).all()
                    and (x >= 0).all(), "Invalid observed MSE")
            require(y.shape == (n, 64, 64) and y.dtype == np.uint8, "Bad forecast")
            loss[w], pictures[w] = x, y
    return loss, pictures


def audit(out, ticks=TICKS, workers=4):
    """Verify every requested checkpoint. For a complete run require an exact file set."""
    ticks = tuple(ticks)
    require(ticks and ticks == tuple(t for t in TICKS if t in ticks) and workers > 0,
            "Unexpected audit schedule")
    folder = out/"Cold"
    directory = folder/"forecasts"
    target, last = questions()
    copy = score(decode(last, target))
    verified, cache, answers, seen = {}, {}, {}, set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def submit(pictures):
            key = tuple(hashlib.sha256(pictures[w]).digest() for w in SIZES)
            if key not in answers:
                answers[key] = pool.submit(decode, pictures, target)
            return answers[key]

        for t in ticks:
            state = json.loads((folder/f"state_{t}.json").read_text())
            names, active = state["weights"], state["active"]
            require(len(names) == 10 and all(re.fullmatch("[0-9a-f]{64}", k) for k in names),
                    "Bad predictor hashes")
            require(active == [] if not t else len(active) == len(set(active)) == 2 and
                    all(type(i) is int and i in range(10) for i in active), "Bad pair")
            seen.update(names)
            cache = {key: cache[key] for key in names if key in cache}
            for name in names:
                if name not in cache:
                    cache[name] = read(directory/f"{name}.npz")
            loss, pixels = zip(*(cache[name] for name in names), strict=True)
            jobs = [submit(p) for p in pixels]
            pair = None
            if t:
                p, q = (pixels[j] for j in active)
                pair = score(submit({w: combine(p[w], q[w]) for w in SIZES}).result())
            rows = [j.result() for j in jobs]
            forced = list(map(score, rows))
            best = {k: max(range(10), key=lambda i: forced[i]["pct"][k]) for k in copy["pct"]}
            expected = dict(tick=t, active=active, Copy=copy, Best=best, forced=forced,
                            Pair=pair, Auto=routed(loss, rows))
            actual = json.loads((folder/f"test_{t}.json").read_text())
            require(set(actual) == set(expected), f"Wrong test fields at {t}")
            for k, value in expected.items():
                require(actual[k] == value, f"Open recount mismatch at {t} for {k}")
            verified[t] = expected
    if ticks == TICKS:
        require({p.stem for p in directory.glob("*.npz")} == seen, "Unexpected forecast inventory")
        require({p.name for p in folder.glob("test_*.json")} == {f"test_{t}.json" for t in TICKS},
                "Unexpected test inventory")
    return verified


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print("Independent open readings verified:", len(audit(args.out)))
