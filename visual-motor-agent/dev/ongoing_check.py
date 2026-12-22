"""Task 00325. Check the uninterrupted assignment stream, private updates and open scores."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import packed_check as P
import spread_check as S
import transition_check as T
import vectors_check as V
import writer_check as W


ARMS = ("One", "Wait24", "Provisional")
SAVES = (0, 500, 3000, 6000, 12000, 24000, 36000, 48000)
SNAPSHOTS = tuple(sorted((*SAVES, 1000)))
LAST = SAVES[-3:]
# Task 00324 verified the full recordings, clip encodings and assignments.
# Hash raw arrays (sorted fields in the NPZ) before taking its first order.
FRAMES = "5d363c9716f2a59af185fa0a9da6b80045d40dd266a455c7f105f2ca8977e576"
CLIPS = "e8ce60cf80489420ccfa1432bfcbf8fc800fbfcc538e0c668178edf8c02dcfb7"
ROUTES = "8f871e2186d29d2fecb5bf51d8ac19d88a21781f5a3ff640a6d03a9df2f2a884"


def updates(t):
    return max(0, t-37)


def keys(clips):
    """One 24-observation key for every training window ending at tick 38 or later."""
    for j in range(6, len(clips)-31, 64):
        start = np.arange(j, min(j+64, len(clips)-31))[:, None]
        yield from S.lag(clips[start+4*np.arange(6)])


def accumulate(features, chosen, held, width, ticks=SAVES):
    require(chosen.shape == held.shape == (len(ARMS), updates(ticks[-1]))
            and chosen.dtype == np.uint8 and (chosen < 3).all() and held.dtype == bool,
            "Invalid assignment sequence")
    sums = np.zeros((len(ARMS), len(ticks), 3, width), np.float64)
    counts = np.zeros(sums.shape[:-1], np.int64)
    n = 0
    for i, tick in enumerate(ticks[1:], 1):
        sums[:, i], counts[:, i] = sums[:, i-1], counts[:, i-1]
        while n < updates(tick):
            x = next(features)
            for j, arm in enumerate(ARMS):
                # Wait24 writes to an existing center during the wait. A
                # provisional write changes the neural view but no center.
                if arm != "Provisional" or not held[j, n]:
                    slot = chosen[j, n]
                    sums[j, i, slot] += x
                    counts[j, i, slot] += 1
            n += 1
    require(next(features, None) is None, "Extra future keys")
    return sums, counts


def inputs(parent, prior):
    movie, clips = (np.load(prior/k) for k in ("frames.npy", "clips.npy"))
    require(movie.shape == (48000, 64, 64) and movie.dtype == np.uint8
            and hashlib.sha256(movie).hexdigest() == FRAMES, "Wrong A-first movie")
    require(clips.shape == (48000, 64, 4, 4) and clips.dtype == np.float32
            and hashlib.sha256(clips).hexdigest() == CLIPS, "Wrong encoded observations")
    routed = E.archived(prior/"routes.npz", ROUTES)
    original = E.archived(parent/"keys.npz", E.KEYS)
    chosen = routed["chosen"][0]
    sums, counts = accumulate(keys(clips), chosen, routed["held"][0], 4096)
    np.testing.assert_allclose(sums[:, -1], routed["sums"][0], atol=1.e-10, rtol=1.e-10, strict=True)
    selection = {}
    for j, arm in enumerate(ARMS):
        record = dict(chosen=chosen[j], sums=sums[j], counts=counts[j])
        for w in S.WORLDS:
            # Empty centers are excluded. At tick zero all are empty and
            # the tie over three unavailable centers falls back to slot zero.
            route = S.classify(original[w], sums[j])
            require((route[0] == 0).all(), "Nonzero starting route")
            np.testing.assert_array_equal(route[-1], routed[w][0, j], strict=True)
            record[w+"_route"] = route
        selection[arm] = record
    return movie, selection


def trace(folder, selection, cfg, source, rate, lr):
    expected = dict(arm=folder.name, source=source, seed=324, saves=list(SAVES),
                    base_sha256=F.SHA256, prior_updates=900480, model=cfg, lr=lr,
                    private=15808, shared=2683392, rate=rate)
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"torch", "cuda", "device"}
            and all(info[k] == v for k, v in expected.items()), "Wrong experiment metadata")
    with np.load(folder/"selection.npz") as f:
        require(set(f) == set(selection), "Wrong routing fields")
        for k, x in selection.items():
            if k == "sums":
                np.testing.assert_allclose(f[k], x, atol=1.e-10, rtol=1.e-10, strict=True)
            else:
                np.testing.assert_array_equal(f[k], x, strict=True, err_msg=k)
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"sha256", "chosen", "losses"}, "Wrong log fields")
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(bytes.fromhex(FRAMES), np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], selection["chosen"], strict=True)
        costs = f["losses"]
    require(costs.shape == (updates(SAVES[-1]), 2) and costs.dtype == np.float32
            and np.isfinite(costs).all() and (costs >= 0).all(), "Invalid update costs")
    return costs


def original(base, ids):
    require(base["updates"] == 900480, "Wrong parent clock")
    values, moments = (np.repeat(base[k].numpy()[..., ids][None], 3, axis=0)
                       for k in ("weights", "moments"))
    return values, moments, np.full(3, base["updates"], np.int64)


def checkpoints(folder, choices, ids, initial):
    result, previous = {}, initial
    for t in SNAPSHOTS:
        clocks = initial[2]+np.bincount(choices[:updates(t)], minlength=3)
        with np.load(folder/f"{t}.npz") as f:
            previous = result[t] = P.snapshot(f, ids, clocks, previous)
    return result


def common(out, selections, states, losses):
    differences = {}
    for a, b in combinations(ARMS, 2):
        changed = np.flatnonzero(selections[a]["chosen"] != selections[b]["chosen"])
        require(len(changed) and changed[0] > 0, "Expected a shared prefix and a later disagreement")
        stop = int(changed[0])
        differences[a+"_"+b] = stop+38
        np.testing.assert_array_equal(losses[a][:stop], losses[b][:stop], strict=True)
        for t in SNAPSHOTS:
            if updates(t) > stop:
                break
            T.equal_state(states[a][t], states[b][t])
            if t in SAVES:
                with np.load(out/a/f"test_{t}.npz") as x, np.load(out/b/f"test_{t}.npz") as y:
                    require(set(x) == set(y), "Different forecast layouts")
                    for k in x:
                        np.testing.assert_array_equal(x[k], y[k], strict=True)
    return differences


def replay(codec, net, base, ids, initial, movie, choices, costs, states, lr):
    n = updates(1000)
    prefix, final = T.replay(codec, net, base, ids, initial, movie[6:1000],
                             choices[:n], costs[:n], updates(500), lr)
    T.equal_state(prefix, states[500])
    T.equal_state(final, states[1000])


def summarize(rows, chosen):
    require(set(rows) == set(map(str, SAVES)) and len(chosen) == updates(SAVES[-1]), "Incomplete run")
    failed = []
    for t in SAVES:
        row = rows[str(t)]
        pct = row["auto"]
        passed = pct["joint"] >= 60 and pct["D"] >= 80 and pct["Discs"] >= 45
        require(passed == row["passed"], "Wrong pass decision")
        if not passed:
            failed.append(t)
    first = next((t for t in SAVES if t not in failed), None)
    stable = next((t for t in SAVES if t > max(failed, default=-1)), None)
    baseline = rows["0"]["auto"]
    delta = {t: {k: v-baseline[k] for k, v in row["auto"].items()} for t, row in rows.items()}
    acquisition = next((t for t in SAVES if rows[str(t)]["auto"]["D"] >= 80), None)
    worst = {}
    for k in ("A", "Discs"):
        loss, t = max(((-delta[str(t)][k], t) for t in SAVES if acquisition is None or t <= acquisition),
                      key=lambda pair: pair[0])
        worst[k] = dict(drop=loss, tick=t)
    return dict(rows=rows, updates=len(chosen), counts=np.bincount(chosen, minlength=3).tolist(),
                failed=failed, first_pass=first, first_sustained=stable, first_d=acquisition,
                advance=all(t not in failed for t in LAST), delta=delta, worst_through_d=worst,
                mean_joint=sum(rows[str(t)]["auto"]["joint"] for t in LAST)/len(LAST))


def audit(out, vision, discs, parent, prior, rates):
    rate, lr = P.rate_choice(json.loads((rates/"summary.json").read_text()))
    require(rate == "Ten" and lr == .0003, "Wrong rate")
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    initial = original(base, ids)
    movie, selections = inputs(parent, prior)
    states, losses = {}, {}
    for arm, sel in selections.items():
        folder = out/arm
        losses[arm] = trace(folder, sel, model.cfg, source, rate, lr)
        states[arm] = checkpoints(folder, sel["chosen"], ids, initial)
    starts = common(out, selections, states, losses)
    print("Verified inputs, test keys, writer clocks and common prefixes", starts, flush=True)
    codec, net = V.initial(vision, "cuda")
    for arm, sel in selections.items():
        replay(codec, net, base, ids, initial, movie, sel["chosen"], losses[arm], states[arm], lr)
        print(arm, "replayed 963 updates through tick 1000", flush=True)
    probes, truth = V.probe_inputs(model), W.targets()
    cpu, decoded, arms = {}, {}, {}
    for arm, sel in selections.items():
        rows = {}
        for i, t in enumerate(SAVES):
            path = out/arm/f"test_{t}.npz"
            data = json.loads(path.with_suffix(".json").read_text())
            P.probe(path, model, probes, base, ids, states[arm][t][0], cpu)
            key = {w: sel[w+"_route"][i] for w in S.WORLDS}
            rows[str(t)] = W.reading(path, data, key, decoded, truth)
        arms[arm] = summarize(rows, sel["chosen"])
        print(arm, "earliest sustained pass", arms[arm]["first_sustained"],
              "failed", arms[arm]["failed"], flush=True)
    archive(out/"summary.json", dict(arms=arms, rate=rate, first_difference=starts), False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "parent", "prior", "rates"):
        p.add_argument("--"+k, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    audit(**vars(p.parse_args()))
