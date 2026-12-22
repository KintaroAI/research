"""Task 00309. Audit the two private learning rates against both archived controls on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import cross_discs
from folio_check import initial, require
from folio_eval import archive
from shift_check import IDS, pixels
import vectors_check as V


SAVES = (0, 500, 3000, 6000, 12000, 24000, 48000, 96000)
REQUIRED = (24000, 48000, 96000)
FLOORS = dict(joint=60, D=80, Discs=45)
RATES = dict(Full=.00003, Vectors=.00003, Triple=.00009, Ten=.00030)
WORLDS = ("A", "D", "Discs")


def inputs():
    """Recreate the D tape from grid seeds, the symbol cycle and the seven-tick clock."""
    hashes = []
    for i in range(192):
        pages = V.cross.pages("D", V.audit.grid("D", i))
        movie = pixels(pages)[(np.arange(500)//7) % 16]
        hashes.append(np.frombuffer(hashlib.sha256(movie).digest(), np.uint8))
    return np.stack(hashes)


def training(folder, source, width, hashes, control):
    info = json.loads((folder/"info.json").read_text())
    expected = dict(control, arm=folder.name, lr=RATES[folder.name], private=width,
                    source=source, saves=list(SAVES), prior_updates=900480, parameters=2699200)
    require(info == expected and info["device"] == "NVIDIA GeForce RTX 3090", "Changed training setup")
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(f["sha256"], hashes, strict=True)
        losses = f["losses"]
    require(losses.shape == (192, 469, 2) and losses.dtype == np.float32
            and np.isfinite(losses).all() and (losses >= 0).all(), "Invalid training losses")
    return losses[0, 0]


def state(f, tick, ids, base):
    require(set(f) == {"indices", "values", "moments", "step"}, "Unexpected private state")
    np.testing.assert_array_equal(f["indices"], ids, strict=True)
    np.testing.assert_array_equal(f["step"], np.int64(900480+469*(tick//500)), strict=True)
    w, m = f["values"], f["moments"]
    require(w.shape == ids.shape and m.shape == (2, len(ids)) and w.dtype == m.dtype == np.float32
            and np.isfinite(w).all() and np.isfinite(m).all() and (m[1] >= 0).all(),
            "Invalid private weights or optimizer state")
    if tick == 0:
        np.testing.assert_array_equal(w, base["weights"].numpy()[ids], strict=True)
        np.testing.assert_array_equal(m, base["moments"].numpy()[:, ids], strict=True)
    return w


def verify_frozen(data, original, tick):
    choices = {}
    for w, n in zip(WORLDS, (896, 896, 1024), strict=True):
        for field in ("_loss", "_sample", "_pixels"):
            a = data[w+field]
            np.testing.assert_array_equal(a[0], original[w+field], strict=True)
            if tick == 0:
                np.testing.assert_array_equal(a[0], a[1], strict=True)
        cost, sample, images = (data[w+k] for k in ("_loss", "_sample", "_pixels"))
        require(cost.shape == (2, n, 2) and np.isfinite(cost).all() and (cost >= 0).all()
                and cost.dtype == np.float32, "Invalid test evidence")
        require(images.shape == (2, n, 64, 64) and images.dtype == np.uint8, "Invalid test frames")
        ids, horizon = ([0], 7) if w == "Discs" else ([0, 384], 6)
        require(sample.shape == (2, len(ids), 8, 64, 64), "Wrong sample layout")
        np.testing.assert_array_equal(sample[:, :, horizon], images[:, ids], strict=True)
        choices[w] = (cost[1].sum(1) < cost[0].sum(1)).astype(np.uint8)
        np.testing.assert_array_equal(choices[w], data[w+"_choice"], strict=True)
    return choices


def correct(world, frames, truth, cache):
    key = world, hashlib.sha256(frames).digest()
    if key not in cache:
        if world == "Discs":
            raw = cross_discs.read(np.arange(1024), frames)
            cache[key] = np.column_stack([raw[k]["hits"] for k in ("food", "poison")])
        else:
            cache[key] = V.audit._read(frames) == truth[world]
    return cache[key]


def recount(row, choices, hits, conflict):
    selected = {}
    for w, ids in choices.items():
        require(row["choice"][w] == np.bincount(ids, minlength=2).tolist(), "Incorrect usage")
        selected[w] = hits[w][ids, np.arange(len(ids))]
    counts = {w: int(selected[w].sum()) for w in ("A", "D")}
    for w, n in counts.items():
        require(row[w]["correct"] == n and row[w]["total"] == 14336, "Letter count")
    both = int((selected["A"] & selected["D"] & conflict).sum())
    pair = row["pairs"]["disagree"]
    require(pair["total"] == 13349 and pair["both"] == both, "Conflict count")
    pct = dict(A=100*counts["A"]/14336, D=100*counts["D"]/14336, joint=100*both/13349)
    for k, name, n in zip(("food", "poison"), ("Discs", "poison"), selected["Discs"].sum(0), strict=True):
        require(row["Discs"][k]["hits"] == n and row["Discs"][k]["n"] == 2048, "Motion count")
        pct[name] = 100*int(n)/2048
    require(row["pct"] == pct, "Incorrect test percentages")


def reading(path, tick, original, truth, cache):
    rows = json.loads(path.with_suffix(".json").read_text())
    V.audit.verify_reading(path, 2, rows, False)
    with np.load(path) as f:
        data = dict(f)
    ids = verify_frozen(data, original, tick)
    hits = {w: np.stack([correct(w, x, truth, cache) for x in data[w+"_pixels"]]) for w in WORLDS}
    conflict = truth["A"] != truth["D"]
    for i, name in enumerate(("First", "Second")):
        recount(rows[name], {w: np.full_like(a, i) for w, a in ids.items()}, hits, conflict)
    best = {w: np.full_like(a, int(rows["Second"]["pct"][w] > rows["First"]["pct"][w]))
            for w, a in ids.items()}
    recount(rows["Informed"], best, hits, conflict)
    recount(rows["Auto"], ids, hits, conflict)
    return dict(auto=rows["Auto"]["pct"], choices=rows["Auto"]["choice"],
                forced=rows["Second"]["pct"], passed=V.joint_scores.passes(rows["Auto"]))


def assess(rows, full, vectors):
    require(set(rows) == set(map(str, SAVES)), "Missing reading")
    passed = [t for t in SAVES if rows[str(t)]["passed"]]
    first = passed[0] if passed else None
    persistent = next((t for t in passed if all(u in passed for u in SAVES if u >= t)), None)
    failures = {}
    for t in REQUIRED:
        low = [k for k, minimum in FLOORS.items() if rows[str(t)]["auto"][k] < minimum]
        if low:
            failures[str(t)] = low
    gap = rows["96000"]["auto"]["joint"] - full["96000"]["auto"]["joint"]
    if gap < -10:
        failures.setdefault("96000", []).append("joint_vs_Full")
    gain = {k: value - vectors["24000"]["auto"][k] for k, value in rows["24000"]["auto"].items()}
    return dict(first_pass=first, first_persistent=persistent,
                later_failures=[t for t in SAVES if first is not None and t > first and t not in passed],
                gain_24k=gain, gap_96k=gap, failed=failures, advance=not failures)


def decide(arms):
    for arm in arms.values():
        arm.update(assess(arm["rows"], arms["Full"]["rows"], arms["Vectors"]["rows"]))
    triple, ten = arms["Triple"], arms["Ten"]
    winner = None
    if triple["advance"]:
        winner = "Triple"
        if ten["advance"] and ten["first_persistent"] < triple["first_persistent"]:
            if all(ten["rows"][str(t)]["auto"]["joint"] >= triple["rows"][str(t)]["auto"]["joint"]-1
                   for t in REQUIRED):
                winner = "Ten"
    elif ten["advance"]:
        winner = "Ten"
    return dict(arms=arms, advance=winner is not None, preferred=winner)


def check(out, parent, vision, discs):
    base, source = V.original(discs, 960000)
    require(base["updates"] == 900480, "Wrong base clock")
    model = initial(vision)
    probes = V.probe_inputs(model)
    first = V.predict_cpu(model, probes, base["weights"])
    hashes = inputs()
    truth = {w: IDS[V.cross.letters(w)[1][:, :, 6]].reshape(-1, 16) for w in ("A", "D")}
    require((truth["A"] != truth["D"]).sum() == 13349, "Bad conflict set")
    control = json.loads((parent/"Vectors"/"info.json").read_text())
    recorded = json.loads((parent/"summary.json").read_text())["arms"]
    with np.load(parent/"Vectors"/"test_0.npz") as f:
        original = {k: f[k][0] for k in f if not k.endswith("_choice")}
    arms, cache, start = {}, {}, None
    for name, lr in RATES.items():
        old = name in ("Full", "Vectors")
        folder = (parent if old else out)/name
        ids = V.expected("Full" if name == "Full" else "Vectors", model.predictor)
        loss = training(folder, source, len(ids), hashes, control)
        if start is None:
            start = loss
        np.testing.assert_array_equal(loss, start, strict=True)
        rows = {}
        for tick in SAVES:
            with np.load(folder/f"{tick}.npz") as f:
                w = state(f, tick, ids, base)
            path = folder/f"test_{tick}.npz"
            if not old or (name == "Vectors" and tick == 0):
                V.spot_check(model, probes, first, base["weights"], ids, w, path)
            rows[str(tick)] = reading(path, tick, original, truth, cache)
        if old:
            require(recorded[name]["private"] == len(ids) and recorded[name]["rows"] == rows,
                    "Archived baseline changed")
        arms[name] = dict(private=len(ids), lr=lr, rows=rows)
        print(name, "all input, state, forecast and score checks passed", flush=True)
    result = decide(arms)
    for name in ("Triple", "Ten"):
        print(name, {k: v for k, v in arms[name].items() if k != "rows"}, flush=True)
    print("Preferred", result["preferred"])
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "parent", "vision", "discs"):
        p.add_argument("--"+k, type=Path, required=True)
    check(**vars(p.parse_args()))
