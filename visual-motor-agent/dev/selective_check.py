"""Task 00329. Audit gradient masks, fixed assignments and every measured forecast."""
import argparse
from itertools import combinations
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
import spread_check as S
import transition_check as T
import vectors_check as V
import writer_check as W


ARMS = ("All", "Pure", "Matched")
STREAM = "78e643f2f6665d387f42febc0b888cc193eaa01645e9ea12b7fced77e5945ce2"
SKIP = 3


def crossed(labels):
    """A 32-frame window from tick 7 through tick 38 is the first update."""
    require(labels.ndim == 1 and len(labels) >= 38, "Missing training histories")
    edges = np.r_[0, np.cumsum(labels[1:] != labels[:-1])]
    return edges[37:] != edges[6:-31]


def masks(chosen, mixed, ticks=O.SNAPSHOTS):
    require(chosen.shape == mixed.shape == (O.updates(ticks[-1]),) and mixed.dtype == bool
            and chosen.dtype == np.uint8 and (chosen < SKIP).all(), "Invalid writer or mask")
    pure = chosen.copy()
    pure[mixed] = SKIP
    matched = chosen.copy()
    rng = np.random.default_rng(329)
    for start, stop in zip(ticks[:-1], ticks[1:], strict=True):
        lo, hi = O.updates(start), O.updates(stop)
        for slot in range(3):
            ix = np.flatnonzero(chosen[lo:hi] == slot)+lo
            n = int(mixed[ix].sum())
            matched[rng.choice(ix, size=n, replace=False)] = SKIP
        np.testing.assert_array_equal(np.bincount(pure[lo:hi], minlength=4),
                                      np.bincount(matched[lo:hi], minlength=4))
    return dict(All=chosen, Pure=pure, Matched=matched)


def validate_costs(costs, written):
    require(costs.dtype == np.float32 and costs.shape == (len(written), 2)
            and np.isfinite(costs).all() and (costs[written == SKIP] == -1).all()
            and (costs[written != SKIP] >= 0).all(), "Bad loss or skipped update")


def trace(folder, control, written):
    # The control's metadata and selection are independently checked by O.trace.
    ref = json.loads((control/"info.json").read_text())
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(ref) and info["arm"] == folder.name and
            all(info[k] == ref[k] for k in ref if k not in ("arm", "cuda", "device", "torch")),
            "Changed experiment settings")
    with np.load(folder/"selection.npz") as f, np.load(control/"selection.npz") as original:
        require(set(f) == set(original), "Changed selection fields")
        for name in original:
            np.testing.assert_array_equal(f[name], original[name], strict=True, err_msg=name)
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"sha256", "chosen", "losses"}, "Unexpected training fields")
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(bytes.fromhex(O.FRAMES), np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], written, strict=True)
        costs = f["losses"]
    validate_costs(costs, written)
    return costs


def checkpoints(folder, written, ids, initial, ticks=O.SNAPSHOTS):
    states, previous = {}, initial
    for t in ticks:
        clocks = initial[2]+np.bincount(written[:O.updates(t)], minlength=4)[:3]
        with np.load(folder/f"{t}.npz") as f:
            previous = states[t] = P.snapshot(f, ids, clocks, previous)
    return states


def common(folders, writes, states, losses):
    first = {}
    for a, b in combinations(ARMS, 2):
        changes = np.flatnonzero(writes[a] != writes[b])
        require(len(changes) and changes[0] > 0, "No comparison prefix or no differing writes")
        end = int(changes[0])
        first[a+"_"+b] = end+38
        np.testing.assert_array_equal(losses[a][:end], losses[b][:end], strict=True)
        for t in O.SNAPSHOTS:
            if O.updates(t) > end:
                break
            T.equal_state(states[a][t], states[b][t])
            if t in O.SAVES:
                name = f"test_{t}.npz"
                with np.load(folders[a]/name) as x, np.load(folders[b]/name) as y:
                    require(set(x) == set(y), "Incompatible test forecasts")
                    for k in x:
                        np.testing.assert_array_equal(x[k], y[k], strict=True)
    for t in O.SNAPSHOTS:
        np.testing.assert_array_equal(states["Pure"][t][2], states["Matched"][t][2], strict=True)
    return first


def summarize(rows, written, mixed):
    summary = O.summarize(rows, written)
    pure, across = (np.bincount(written[ix], minlength=4) for ix in (~mixed, mixed))
    counts = (pure+across)[:3]
    return dict(summary, pure=pure.tolist(), mixed=across.tolist(), counts=counts.tolist(),
                updates=int(counts.sum()), mean_d=sum(rows[str(t)]["auto"]["D"] for t in O.LAST)/3)


def decision(arms, first, rate):
    require(arms["Pure"]["counts"] == arms["Matched"]["counts"] and
            arms["Pure"]["updates"] == arms["Matched"]["updates"], "Unmatched budgets")
    pure = arms["Pure"]
    gaps = {}
    for name in ("All", "Matched"):
        gaps[name] = {k: pure[k]-arms[name][k] for k in ("mean_d", "mean_joint")}
    advance = pure["advance"] and min(x["mean_d"] for x in gaps.values()) >= 2
    return dict(arms=arms, first_difference=first, rate=rate, gaps=gaps, advance=advance)


def audit(out, vision, discs, parent, prior, rates, control):
    rate, lr = P.rate_choice(json.loads((rates/"summary.json").read_text()))
    require(rate == "Ten" and lr == .0003, "Wrong learning rate")
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    initial = O.original(base, ids)
    movie, selectors = O.inputs(parent, prior)
    selector = selectors["Provisional"]
    labels = E.archived(prior/"stream.npz", STREAM)["labels"]
    mixed = crossed(labels)
    writes = masks(selector["chosen"], mixed)
    folders = dict(All=control/"Provisional", Pure=out/"Pure", Matched=out/"Matched")
    losses = dict(All=O.trace(folders["All"], selector, model.cfg, source, rate, lr))
    states = {}
    for name, folder in folders.items():
        if name != "All":
            losses[name] = trace(folder, folders["All"], writes[name])
        states[name] = checkpoints(folder, writes[name], ids, initial)
    first = common(folders, writes, states, losses)
    print("Verified gradients allowed, skipped costs, counts and first disagreements", first, flush=True)
    codec, net = V.initial(vision, "cuda")
    for name, written in writes.items():
        O.replay(codec, net, base, ids, initial, movie, written, losses[name], states[name], lr)
        print(name, "replayed through tick 1000, checking both checkpoints", flush=True)
    probes, truth = V.probe_inputs(model), W.targets()
    cpu, decoded, arms = {}, {}, {}
    for name, folder in folders.items():
        rows = {}
        for i, t in enumerate(O.SAVES):
            path = folder/f"test_{t}.npz"
            data = json.loads(path.with_suffix(".json").read_text())
            P.probe(path, model, probes, base, ids, states[name][t][0], cpu)
            key = {w: selector[w+"_route"][i] for w in S.WORLDS}
            rows[str(t)] = W.reading(path, data, key, decoded, truth)
        if name == "All":
            prior_arm = json.loads((control/"summary.json").read_text())["arms"]["Provisional"]
            require(O.summarize(rows, writes[name]) == prior_arm, "Altered All control")
        arms[name] = summarize(rows, writes[name], mixed)
        print(name, "pure", arms[name]["pure"], "mixed", arms[name]["mixed"],
              "failed", arms[name]["failed"], flush=True)
    result = decision(arms, first, rate)
    print("Pure minus each control", result["gaps"], "advance", result["advance"], flush=True)
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "parent", "prior", "rates", "control"):
        p.add_argument("--"+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    audit(**vars(p.parse_args()))
