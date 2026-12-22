"""Task 00282. Independently check the isolated readout and archived open forecasts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import cross_discs
from loop_audit import GAPS, TIMES, VIEWS, paired, relation
import loop_data
from priming_audit import load, read, recount, require


BRANCH = ("up", "bias", "down")
BASELINES = {"Before": "Budget", "Shared": "Budget_24000"}
ROUTES = ("Marker", "Learned")


def compare(base, saved, steps):
    """Adam inherits the calibration clock. Only slot zero can advance."""
    for section in ("model", "adam"):
        require(set(base[section]) == set(saved[section]), f"Unexpected {section} fields")
    for key, weight in base["model"].items():
        old = (weight, *base["adam"].get(key, ()))
        new = (saved["model"][key], *saved["adam"].get(key, ()))
        for a, b in zip(old, new, strict=True):
            require(a.shape == b.shape and a.dtype == b.dtype and torch.isfinite(b).all(),
                    f"Invalid {key} state")
            if key in BRANCH and steps:
                require(torch.equal(a[1:], b[1:]), f"{key} protected slot changed")
            else:
                require(torch.equal(a, b), f"{key} frozen state changed")
        if key in base["adam"]:
            require((new[2] >= 0).all(), f"{key} Adam variance")
        if key in BRANCH:
            require(new[-1][0].item() == old[-1][0].item()+steps, f"{key} clock")
            if steps:
                require(not torch.equal(weight[0], new[0][0]), f"{key} reserve was unchanged")


def training(folder, original):
    order = torch.randperm(24000, generator=torch.Generator().manual_seed(282))
    digest = hashlib.sha256(order.numpy()).hexdigest()
    control = load(original, "Budget_24000")
    require((control["order"], control["rows"], control["batch"]) ==
            (digest, 24000, 4), "Unexpected comparison stream")
    base = load(original, "Budget")
    calibration = load(original, "Budget_calibrate_trace")
    require(calibration.shape == (5250, 14) and not calibration[-1024:, 6].any(),
            "Branch zero was active during the selection interval")
    trace = load(folder, "trace")
    require(trace.shape == (6000, 2) and trace.dtype == torch.float32
            and torch.isfinite(trace).all() and (trace >= 0).all(), "Invalid loss trace")
    for t in TIMES:
        name = f"Reserve_{t}"
        current = load(folder, name)
        require((current["name"], current["order"], current["batch"], current["rows"]) ==
                (name, digest, 4, t), f"{name} schedule")
        compare(base, current, t//4)
    print("Matched Budget fork, N shuffle, all clocks and protected parameters and moments.", flush=True)


def inputs(out, source):
    """Hash only the N stream and the six original open tests."""
    published = json.loads((source/"manifest.json").read_text())
    manifest = json.loads((out/"manifest.json").read_text())
    expected = {"train_N", *("test_"+key for key in VIEWS)}
    require(manifest == {k: published[k] for k in expected}, "Different streams from vm-00266")
    digest, seen = hashlib.sha256(), 0
    for batch in loop_data.train("N"):
        digest.update(batch)
        seen += len(batch)
    require(seen == 24000 and manifest["train_N"] == dict(n=seen, sha256=digest.hexdigest()),
            "Wrong N stream")
    labels = {}
    for key, shape in VIEWS.items():
        digest, seen, pieces = hashlib.sha256(), 0, []
        for history, target in loop_data.test(key):
            digest.update(history)
            if key != "Discs":
                pieces.append(read(target[:, 6]))
            if key in ("R", "N"):
                require(history.shape[1] == 4*(3+GAPS[seen//256]), f"{key} delay order")
                relation(history, pieces[-1], key)
            seen += len(history)
        require(seen == shape[0] and manifest["test_"+key] == dict(n=seen, sha256=digest.hexdigest()),
                f"Wrong {key} stream")
        if pieces:
            labels[key] = np.concatenate(pieces)
    print("Matched the original N stream and all six open inputs.", flush=True)
    return labels


def read_pages(out, name):
    with np.load(out/"pages"/(name+".npz"), allow_pickle=False) as archive:
        pages = dict(archive)
    require(set(pages) == set(VIEWS), f"{name} forecast keys")
    for key, shape in VIEWS.items():
        x = pages[key]
        require(x.dtype == np.uint8 and x.shape == (*shape,64,64), f"{name} {key} forecasts")
    return pages


def scores(pages, labels):
    row = recount(pages, [labels[k] for k in ("A", "D", "O")])
    extra, gaps = paired(pages["R"], pages["N"], labels)
    row["counts"].update(extra.pop("counts"))
    row.update(extra, gaps=gaps)
    return row


def split(mask):
    require(mask.shape == (6400,) and mask.dtype == np.bool_, "Invalid routing mask")
    slices = np.split(mask, np.cumsum([x[0] for x in VIEWS.values()])[:-1])
    return dict(zip(VIEWS, slices, strict=True))


def check_routes(before, marker, learned, prescribed, choices, tick):
    """Every protected view must match the fork. Selection is per window."""
    for key in VIEWS:
        on = choices[key]
        require(np.all(prescribed[key] == (key == "N")), f"Marker {key} selection")
        require(tick or not on.any(), "Learned routing enabled before adaptation")
        if key != "N":
            require(np.array_equal(marker[key], before[key]), f"Unexpected Marker {key} change")
        else:
            require(np.array_equal(learned[key][on], marker[key][on]), "Active N pages differ")
        require(np.array_equal(learned[key][~on], before[key][~on]), f"Unselected {key} pages differ")


def false_positives(before, learned, choices, labels):
    """Count misdirected old windows and individual glyph or food errors."""
    detail = {}
    for key, on in choices.items():
        if key == "N" or not on.any():
            continue
        base, new = before[key][on], learned[key][on]
        if key == "Discs":
            ref, hit = (cross_discs.read(np.flatnonzero(on), p)["food"]["hits"] for p in (base, new))
            total = 2*len(hit)
        else:
            ref, hit = (read(p[:, 0] if key in ("A","D") else p) == labels[key][on] for p in (base, new))
            total = hit.size
        detail[key] = dict(windows=int(on.sum()), n=total, errors=int(total-hit.sum()),
                           before_errors=int(total-ref.sum()))
    return detail


def meets_threshold(row):
    """Use unrounded counts, with a separate floor for each untrained gap."""
    def passes(count, pct):
        return 100*count["hits"] >= pct*count["n"]

    return (passes(row["counts"]["both"], 95)
            and all(passes(row["gaps"][g]["counts"]["both"], 90) for g in ("12", "16")))


def forecasts(out, source, labels):
    prior = json.loads((source/"summary.json").read_text())
    summary = json.loads((out/"summary.json").read_text())
    with np.load(out/"routes.npz", allow_pickle=False) as masks:
        routes = {key: split(masks[key]) for key in masks}
    names = {f"{name}_{t}" for t in TIMES for name in ROUTES}
    require(set(routes) == names and set(summary) == names | set(BASELINES)
            and set(summary) == {p.stem for p in (out/"pages").glob("*.npz")},
            "Missing or unexpected forecasts")
    for name, ref in BASELINES.items():
        pages = read_pages(out, name)
        for key, array in read_pages(source, ref).items():
            require(np.array_equal(pages[key], array), f"{name} {key} pixels differ")
        require(scores(pages, labels) == summary[name] == prior[ref], f"{name} counts differ")
    print("Matched Before and Shared to the original Budget archives.", flush=True)
    before = read_pages(out, "Before")

    def check(tick):
        a, b = (f"{name}_{tick}" for name in ROUTES)
        marker, learned = read_pages(out, a), read_pages(out, b)
        choices = routes[b]
        check_routes(before, marker, learned, routes[a], choices, tick)
        for name, pages in ((a, marker), (b, learned)):
            require(scores(pages, labels) == summary[name], f"{name} scores differ")
        wrong = false_positives(before, learned, choices, labels)
        missed = int((~choices["N"]).sum())
        return wrong, missed, meets_threshold(summary[a]), meets_threshold(summary[b])

    with ThreadPoolExecutor(max_workers=3) as pool:
        for t, (wrong, missed, marker, learned) in zip(TIMES, pool.map(check, TIMES), strict=True):
            print(t, "old false positives", wrong, "N misses", missed,
                  "accuracy thresholds Marker", marker, "Learned", learned, flush=True)


def audit(out, source):
    training(out/"Run", source/"Run")
    forecasts(out, source, inputs(out, source))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "source"):
        parser.add_argument("--"+arg, required=True, type=Path)
    audit(**vars(parser.parse_args()))
