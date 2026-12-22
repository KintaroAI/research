"""Task 00331. Audit the fixed writer pause on the original A-first recording."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import ongoing_check as O
import packed_check as P
import patience_check as H
import selective_check as C
import spread_check as S
from steady_check import pauses
import transition_check as T
import vectors_check as V
import writer_check as W


# Raw movie digest in the training logs. The second hash covers all task 323
# route arrays, sorted by name and independent of the NPZ compression.
FRAMES = "44aae58d9bd8e84b58a8c759b9f23c09e5001bb7623a4a578c44803e8b7c390e"
ROUTES = "7dd0167af11e7fc4d28cbb5253136c275df7e420e48207ab6f358620131e3366"


def committed(features, chosen, held, width, ticks=O.SAVES):
    """Count held assignments for writing but omit them from visual centers."""
    require(chosen.shape == held.shape == (O.updates(ticks[-1]),)
            and chosen.dtype == np.uint8 and (chosen < 3).all() and held.dtype == bool,
            "Wrong Provisional route")
    sums = np.zeros((len(ticks), 3, width), np.float64)
    counts = np.zeros(sums.shape[:-1], np.int64)
    start = 0
    for k, tick in enumerate(ticks[1:], 1):
        sums[k], counts[k] = sums[k-1], counts[k-1]
        end = O.updates(tick)
        for i in range(start, end):
            key = next(features)
            if not held[i]:
                sums[k, chosen[i]] += key
                counts[k, chosen[i]] += 1
        start = end
    require(next(features, None) is None, "Unused routing observation")
    return sums, counts


def inputs(parent, prior, routes):
    for name in ("frames.npy", "clips.npy"):
        H.verify(prior/name, H.FILES[name])
    movie = np.load(prior/"frames.npy")
    require(hashlib.sha256(movie).hexdigest() == FRAMES, "Wrong movie for training")
    clips = np.load(prior/"clips.npy", mmap_mode="r")
    routed = E.archived(routes/"routes.npz", ROUTES)
    cases = E.archived(parent/"keys.npz", E.KEYS)
    chosen = routed["chosen"][0, 2]
    sums, counts = committed(O.keys(clips), chosen, routed["held"][0, 2], 4096)
    np.testing.assert_allclose(sums[-1], routed["sums"][0, 2], strict=True, rtol=1.e-10, atol=1.e-10)
    selector = dict(chosen=chosen, sums=sums, counts=counts)
    for w in S.WORLDS:
        route = S.classify(cases[w], sums)
        require((route[0] == 0).all(), "Wrong zero-shot fallback")
        np.testing.assert_array_equal(route[-1], routed[w][0, 2], strict=True)
        selector[w+"_route"] = route
    return movie, selector


def masks(chosen):
    steady = chosen.copy()
    steady[pauses(chosen)] = C.SKIP
    return dict(All=chosen, Steady=steady)


def trace(folder, selector, written, model, source, rate, lr):
    meta = json.loads((folder/"info.json").read_text())
    expected = dict(arm=folder.name, seed=321, saves=list(O.SAVES), source=source,
                    model=model, base_sha256=F.SHA256, prior_updates=900480, private=15808,
                    shared=2683392, rate=rate, lr=lr)
    require(set(meta) == set(expected) | {"torch", "cuda", "device"} and
            all(meta[k] == v for k, v in expected.items()), "Changed trial settings")
    with np.load(folder/"selection.npz") as f:
        require(set(f) == set(selector), "Wrong selection fields")
        for k, x in selector.items():
            if k == "sums":
                np.testing.assert_allclose(f[k], x, rtol=1.e-10, atol=1.e-10, strict=True)
            else:
                np.testing.assert_array_equal(f[k], x, strict=True, err_msg=k)
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Wrong training fields")
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(bytes.fromhex(FRAMES), np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], written, strict=True)
        costs = f["losses"]
    C.validate_costs(costs, written)
    return costs, meta["device"]


def paired_device(devices):
    name = devices["All"]
    require(isinstance(name, str) and name.strip() and devices["Steady"] == name,
            "Both policies must use the same GPU model")
    return name


def common(out, writes, states, losses):
    changed = np.flatnonzero(writes["All"] != writes["Steady"])
    require(changed.size and changed[0] > 0, "Missing common prefix or first pause")
    stop = int(changed[0])
    np.testing.assert_array_equal(losses["All"][:stop], losses["Steady"][:stop], strict=True)
    for t in O.SNAPSHOTS:
        if O.updates(t) > stop:
            break
        T.equal_state(states["All"][t], states["Steady"][t])
        if t in O.SAVES:
            filename = f"test_{t}.npz"
            with np.load(out/"All"/filename) as a, np.load(out/"Steady"/filename) as b:
                require(set(a) == set(b), "Incompatible forecasts")
                for k in a:
                    np.testing.assert_array_equal(a[k], b[k], strict=True)
    return dict(All_Steady=stop+38)


def decision(arms, first, rate):
    gain = {k: arms["Steady"][k]-arms["All"][k] for k in ("mean_d", "mean_joint")}
    advance = arms["Steady"]["advance"] and gain["mean_d"] >= 2
    return dict(arms=arms, first_difference=first, rate=rate, gaps=dict(All=gain), advance=advance)


def audit(out, vision, discs, parent, prior, rates, routes):
    rate, lr = P.rate_choice(json.loads((rates/"summary.json").read_text()))
    require(rate == "Ten" and lr == .0003, "Wrong learning rate")
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    initial = O.original(base, ids)
    movie, selector = inputs(parent, prior, routes)
    writes = masks(selector["chosen"])
    states, losses, devices = {}, {}, {}
    for name, written in writes.items():
        folder = out/name
        losses[name], devices[name] = trace(folder, selector, written, model.cfg, source, rate, lr)
        states[name] = C.checkpoints(folder, written, ids, initial)
    device = paired_device(devices)
    print("Matched training device", device, flush=True)
    first = common(out, writes, states, losses)
    print("Verified inputs, selection, masks, clocks and divergence", first, flush=True)
    codec, net = V.initial(vision, "cuda")
    for name, written in writes.items():
        O.replay(codec, net, base, ids, initial, movie, written, losses[name], states[name], lr)
        print(name, "replayed through tick 1000 and checked both saved states", flush=True)
    mixed = C.crossed(E.archived(prior/"stream.npz", H.STREAM)["labels"])
    probes, truth = V.probe_inputs(model), W.targets()
    cpu, decoded, arms = {}, {}, {}
    for name, written in writes.items():
        rows = {}
        for i, t in enumerate(O.SAVES):
            path = out/name/f"test_{t}.npz"
            data = json.loads(path.with_suffix(".json").read_text())
            P.probe(path, model, probes, base, ids, states[name][t][0], cpu)
            key = {w: selector[w+"_route"][i] for w in S.WORLDS}
            rows[str(t)] = W.reading(path, data, key, decoded, truth)
        arms[name] = C.summarize(rows, written, mixed)
        print(name, "pure", arms[name]["pure"], "mixed", arms[name]["mixed"],
              "failed", arms[name]["failed"], flush=True)
    result = decision(arms, first, rate)
    result["device"] = device
    print("Steady minus All", result["gaps"], "advance", result["advance"], flush=True)
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "parent", "prior", "rates", "routes"):
        p.add_argument("--"+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    audit(**vars(p.parse_args()))
