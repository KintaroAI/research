"""Task 00286. Independent CPU audit of open observations, routes and scored images."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from loop_audit import GAPS
from priming_audit import read, recount, require
from reserve_audit import read_pages
import stream_audit as A


ARMS = ("Visible", "Hidden", "VisibleFixed", "HiddenFixed")
ROWS = {f"{arm}_{t}": t for t in A.SAVES for arm in ARMS}
OLDER = ("A", "D", "O", "Discs")


def inputs(source):
    import hidden_data
    import stream_data

    require(tuple(hidden_data.BLOCKS) == (20, 40, 28, 40), "Changed evaluation blocks")
    indices = np.arange(7936)
    rules = indices[3328:].reshape(3, 6, 128, 2)
    ordered = [indices[:3328]]
    for i in range(6):
        for block in np.split(rules[:, i], (20, 60, 88), axis=1):
            ordered.append(block[[0, 2, 1]].flatten())
    require(np.array_equal(np.concatenate(ordered), hidden_data.order()), "Changed feedback order")
    labels = A.inputs(source)
    require(np.all(labels["R"] != labels["N"]), "R and N answers must conflict at every position")
    for key in A.SHAPES:
        original = stream_data.test(key)
        visible = hidden_data.test(key, False)
        hidden = hidden_data.test(key, True)
        for (x, y), (v, vy), (h, hy) in zip(original, visible, hidden, strict=True):
            require(np.array_equal(x, v) and np.array_equal(y, vy) and np.array_equal(y, hy),
                    f"{key} visible observations or targets changed")
            if key != "N":
                require(np.array_equal(x, h), f"{key} hidden observations changed")
    for (r, _), (n, _) in zip(hidden_data.test("R", True), hidden_data.test("N", True), strict=True):
        require(r.dtype == n.dtype == np.uint8 and np.array_equal(r, n),
                "Hidden R and N histories are distinguishable")
    print("Matched both sets of inputs and opposite answers on identical hidden R/N.", flush=True)
    return labels


def scores(pages, labels):
    """Count from rendered glyphs, dropping only each block's first two windows."""
    row = recount(pages, [labels[k] for k in ("A", "D", "O")])
    masks = {}
    for key in ("R", "N", "S"):
        hit = read(pages[key]) == labels[key]
        masks[key] = hit.reshape(6, 128, 2, 16).all(axis=2)
    masks["both"] = np.logical_and(masks["R"], masks["N"])
    masks["all"] = np.logical_and(masks["both"], masks["S"])

    def add(result, select):
        for key, mask in masks.items():
            subset = select(mask)
            count = int(subset.sum())
            result[key] = 100*count/subset.size
            result["counts"][key] = dict(hits=count, n=subset.size)
        return result

    add(row, lambda x: x)
    row["gaps"] = {str(g): add({"counts": {}}, lambda x: x[i]) for i, g in enumerate(GAPS)}
    row["interior"] = add({"counts": {}}, lambda x: np.delete(x, [0, 20, 60, 88], axis=1))
    return row


def changed(a, b):
    return (a != b).reshape(len(a), -1).any(axis=1)


def check_paths(name, mask, pages, original):
    """A shared marker can change R. Every use of the default must still match Budget."""
    sizes = [shape[0] for shape in A.SHAPES.values()]
    require(mask.shape == (sum(sizes),) and mask.dtype == np.int8 and np.isin(mask, A.SLOTS).all(),
            f"{name} invalid slot choices")
    require(ROWS[name] or np.all(mask == -1), f"{name} non-default at zero")
    routes = dict(zip(A.SHAPES, np.split(mask, np.cumsum(sizes)[:-1]), strict=True))
    hist = {}
    for key, choices in routes.items():
        ref = "R" if name.startswith("Hidden") and key == "N" else key
        diff = changed(pages[key], original[ref])
        require(not diff[choices == -1].any(), f"{name} changed default {key}")
        if key in OLDER:
            require(not diff.any(), f"{name} changed protected {key}")
        hist[key] = tuple(int(np.count_nonzero(choices == slot)) for slot in A.SLOTS)
    if name.startswith("HiddenFixed"):
        require(np.array_equal(routes["R"], routes["N"]), f"{name} fixed choices differ")
        require(np.array_equal(pages["R"], pages["N"]), f"{name} fixed images differ")
    return hist, int(changed(pages["R"], original["R"]).sum())


def forecasts(out, source, previous, labels):
    summary = json.loads((out/"summary.json").read_text())
    prior = json.loads((previous/"summary.json").read_text())
    with np.load(out/"routes.npz", allow_pickle=False) as saved:
        routes = dict(saved)
    with np.load(previous/"routes.npz", allow_pickle=False) as saved:
        earlier = {t: saved[f"Learned_{t}"] for t in A.SAVES}
    require(set(summary) == set(routes) == set(ROWS) == {p.stem for p in (out/"pages").glob("*.npz")},
            "Missing or unexpected forecast archives")
    original = read_pages(source, "Budget")
    original["S"] = A.load_pages(previous, "Learned_0")["S"]

    def check(name):
        pages = A.load_pages(out, name)
        hist, r_changed = check_paths(name, routes[name], pages, original)
        row = scores(pages, labels)
        require(row == summary[name], f"{name} scores differ")
        if name.startswith("HiddenFixed"):
            require(row["both"] == row["all"] == 0, "Fixed paths solved incompatible orders")
        comparison = {}
        if name.startswith("Visible_"):
            tick = ROWS[name]
            ref = f"Learned_{tick}"
            old = A.load_pages(previous, ref)
            comparison["windows"] = {k: int(changed(pages[k], old[k]).sum()) for k in pages}
            comparison["routes"] = int((routes[name] != earlier[tick]).sum())
            comparison["all_hits_delta"] = (row["counts"]["all"]["hits"]
                                             - prior[ref]["counts"]["all"]["hits"])
        return hist, r_changed, 12288-row["counts"]["R"]["hits"], comparison

    print("Slots in order", A.SLOTS, flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for name, (hist, changes, misses, comparison) in zip(ROWS, pool.map(check, ROWS), strict=True):
            print(name, hist, "R windows changed", changes, "paired R misses", misses,
                  "vs vm-00270", comparison, flush=True)
    for arm in ARMS:
        passes = [t for t in A.SAVES if A.accurate(summary[f"{arm}_{t}"])]
        print(arm, "open accuracy passes", passes, flush=True)


def audit(out, source, previous):
    forecasts(out, source, previous, inputs(source))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "source", "previous"):
        parser.add_argument("--"+key, type=Path, required=True)
    audit(**vars(parser.parse_args()))
