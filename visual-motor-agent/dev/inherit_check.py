"""Task 00357. Verify the matched candidate initialization, early optimizer steps and skill scores."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import buffer_check as H
import circuit_check as U
import competition_check as L
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import fourth_check as J
import nearby_check as N
import packed_check as P
import repack_check as D
import synapse_check as Y
import transition_check as T
import twokeys_check as K
import vectors_check as V
import veto_check as Q
import writer_check as W

ARMS = ("Full", "Values", "Base")
TICKS = (0, 44, 64, 100, 150, 250, 500, 1000, 3000, 6000)
COMMON = (0, 500, 3000, 6000)
SELECT = "e4234d85f41e428bf40868a6a75896533eeeb50ea4634241b7106b5cf93820de"
TRACE = "7edfb2cd872e9e73d1f594d99dd8e3b9a4a08003d0f79e4494802221c4374011"
BLOCKS = "b0bc8e101d27209b754c0bd32bac18d449da6284b5641dacd62bf2fac28d8416"


def seed(arm, parent, base):
    values, moments, step = parent
    if arm == "Full":
        return parent
    require(arm in ("Values", "Base"), "Unknown initialization")
    return (values if arm == "Values" else base), np.zeros_like(moments), np.int64(0)


def selections(out, nearby, repack, parent, cal, discs, previous):
    for filename, digest in D.SHA.items():
        require(all(A.digest(folder/filename) == digest for folder in (out, nearby, repack)),
                "Different inherited inputs "+filename)
    movie = np.load(out/"frames.npy", mmap_mode="r")
    clips = np.load(out/"clips.npy", mmap_mode="r")
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Different error calibration")
    flags = np.load(out/"loss.npy")[:TICKS[-1]].sum(1) > bounds["thresholds"]["Maximum"]
    record = D.route(A.features(clips[:len(flags)+28], len(flags)), flags, previous, TICKS)
    np.testing.assert_array_equal(np.flatnonzero(record["split"]), [43])
    require(record["parent"] == 1 and record["writes"][43] == 3 and
            np.isin(record["writes"][43:], [3, 4]).all(), "Different split or unexpected writer")
    root = E.archived(parent/"keys.npz", E.KEYS)
    keys = {k: root[k] for k in ("A", "D", "Discs")}
    for w, name in (("E", "letter"), ("Breakout", "breakout"), ("F", "nearby")):
        keys[w] = np.load(out/f"{name}_keys.npy")
    D.lookup(record, keys)
    old = E.archived(repack/"Cede"/"selection.npz", SELECT)
    require(set(old) == set(record), "Different selector fields")
    for k, v in old.items():
        if not v.ndim:
            expected, reported = v, record[k]
        elif len(v) == U.LENGTH:
            expected, reported = v[:len(flags)], record[k]
        else:
            expected = v[np.searchsorted(old["ticks"], COMMON)]
            reported = record[k][np.searchsorted(TICKS, COMMON)]
        if k in ("similarity", "threshold", "sums"):
            np.testing.assert_allclose(reported, expected, rtol=1.e-6, atol=1.e-7, strict=True)
        else:
            np.testing.assert_array_equal(reported, expected, strict=True)
    return movie, record


def snapshots(folder, ids, opening, prior, writes, hashes, child):
    """Use the inherited parent state, base and zero clock independently of saved child rows."""
    joined = np.r_[prior, writes]
    visible, slow, pending = {}, {}, {}
    n = len(prior)
    # At the seam the incoming 54 provisional court steps still require 10 new steps
    # to promote the older 32. Every mixed update is then lost at the first refusal.
    origin = H.ledger(prior, D.IDLE)
    require(origin["run"] == 47958 and (writes[:12] == 0).all() and
            (writes[12:43] == D.IDLE).all(), "Wrong pre-split trajectory")
    for t in TICKS:
        applied = joined[:n+t]
        p = H.ledger(applied, D.IDLE)
        resident = np.array([1, 3] if t else [0, 1, 2], np.int64)
        if t:
            require(p["confirmed"][0] == origin["pending"] and
                    not (p["status"][n:n+43] == H.STORED).any(), "Unexpected retained mixed update")
            stored = np.r_[opening[1][2], child[2]]
            stored[0] = opening[2][2]
            stored[3] += (p["status"][n:] == H.STORED).sum()
            live = stored.copy()
            live[3] += (p["status"][n:] == H.LIVE).sum()
        else:
            stored, live = opening[1][2], opening[0][2]
        slow[t] = D.state(folder/f"slow_{t}.npz", ids, resident, stored)
        visible[t] = D.state(folder/f"{t}.npz", ids, resident, live)
        pending[t] = H.pending_state(folder/f"pending_{t}.npz", len(ids), p, stored, hashes)
        if not t:
            for branch, expected in zip((visible, slow, pending), opening, strict=True):
                T.equal_state(branch[0], expected)
            continue
        for branch in (slow, visible):
            T.equal_state(D.row(branch[t], 1, resident), H.row(opening[1], 1))
            np.testing.assert_array_equal(branch[t][0][0], opening[2][0], strict=True)
            np.testing.assert_array_equal(branch[t][0][2], opening[1][0][2], strict=True)
        when = p["confirmed"][3]
        point = D.row(slow[t], 3, resident)
        if when is None:
            T.equal_state(point, child)
        else:
            np.testing.assert_array_equal(H.digest(*point), hashes[when], strict=True)
        if p["active"] != 3:
            T.equal_state(D.row(visible[t], 3, resident), point)
        if p["pending"] == n+t:
            T.equal_state(D.row(visible[t], 3, resident), pending[t])
    return visible, slow, pending


def repeat(repack, costs, folder):
    control = repack/"Cede"
    original = E.archived(control/"training.npz", TRACE)
    np.testing.assert_array_equal(costs, original["losses"][:len(costs)], strict=True)
    history = E.archived(control/"blocks.npz", BLOCKS)
    with np.load(folder/"blocks.npz") as f:
        for k, a in history.items():
            np.testing.assert_array_equal(f[k], a[history["tick"] <= len(costs)], strict=True)
    for tick in COMMON:
        for prefix in ("", "slow_", "pending_"):
            name = f"{prefix}{tick}.npz"
            with np.load(control/name) as old, np.load(folder/name) as new:
                require(set(old) == set(new), "Wrong reference fields")
                for k in old:
                    np.testing.assert_array_equal(new[k], old[k], strict=True, err_msg=name)


def replay_prefix(codec, net, base, ids, prior, opening, movie, writes, costs, saved, hashes, child):
    """Ordinary per-parameter AdamW up to tick 1,000, including every early measurement."""
    visible, slow, pending = saved
    n = len(prior)
    prefix = writes[:1000]
    joined = np.r_[prior, prefix]
    trajectory = {H.ledger(prior, D.IDLE)["pending"]: opening[2]}
    for begin, end, slot in H.spans(prefix, D.IDLE):
        if not begin:
            require(slot == 0, "Expected inherited court tail")
            point = H.row(opening[0], slot)
        else:
            require(slot == 3, "Wrong new specialist")
            when = H.ledger(joined[:n+begin], D.IDLE)["confirmed"][3]
            point = child if when is None else trajectory[when]
        stops = {k-n for k in hashes if n+begin < k <= n+end} | {end}
        stops.update(t for t in TICKS if begin < t <= end)
        for hi in sorted(stops):
            v, m, loss = P.replay(codec, net, base, ids, point, movie[begin:hi+31].copy(), A.LR)
            np.testing.assert_array_equal(loss, costs[begin:hi], strict=True)
            point = trajectory[n+hi] = v, m, np.int64(point[2]+hi-begin)
            if n+hi in hashes:
                np.testing.assert_array_equal(H.digest(*point), hashes[n+hi], strict=True)
            begin = hi
    for t in TICKS:
        if not 44 <= t <= 1000:
            continue
        p = H.ledger(joined[:n+t], D.IDLE)
        when = p["confirmed"][3]
        expected = child if when is None else trajectory[when]
        T.equal_state(D.row(slow[t], 3, [1, 3]), expected)
        live = trajectory[n+t] if p["active"] == 3 else expected
        T.equal_state(D.row(visible[t], 3, [1, 3]), live)
        if p["pending"] is not None:
            T.equal_state(pending[t], trajectory[p["pending"]])


def trace(folder, source, relative, movie, record):
    expected = dict(arm=folder.name, source=source, source_arm="Cede", seed=N.SEED, block=H.BLOCK,
                    saves=list(TICKS), resume_sha256=A.digest(relative/"Cede"/"48000.npz"),
                    private=15808, shared=2683392, lr=A.LR)
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"device", "torch", "cuda"}
            and all(info[k] == v for k, v in expected.items()), "Changed settings")
    K.selection(folder/"selection.npz", record)
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "sha256", "losses"}, "Incorrect training archive")
        raw = hashlib.sha256(movie[:TICKS[-1]+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(raw, np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], record["writes"], strict=True)
        costs = f["losses"]
    active = record["writes"] < D.IDLE
    require(costs.shape == (len(active), 2) and costs.dtype == np.float32 and np.isfinite(costs).all()
            and (costs[active] >= 0).all() and (costs[~active] == -1).all(), "Invalid costs")
    return costs, info["device"]


def score(slots, keys, truth, copied, prior=None):
    rows = N.scores(slots, keys, truth, copied)
    if prior is not None:
        require(rows == prior, "Previous evaluation differs at a common checkpoint")
    f = np.stack([s["F"][1] for s in slots])
    common = truth["D"] == truth["F"]
    require(common.sum() == 11648, "Wrong unchanged-letter denominator")
    choices = dict(Key=keys["F"], Auto=np.stack([s["F"][0] for s in slots]).argmin(0))
    for j, method in enumerate(Q.FORCED[:len(slots)]):
        choices[method] = np.full(len(common), j)
    if len(slots) == 5:
        # Force only F, preserving each Key D decision to isolate the cost of F routing.
        ids = choices["ForcedF"] = choices["Fourth"]
        rows["ForcedF"] = N.scores(slots, dict(keys, F=ids), truth, copied)["Key"]
    for name, ix in choices.items():
        hits = f[ix, np.arange(len(ix))] == truth["F"]
        rows[name]["pct"]["F_common"] = 100*(int(hits[common].sum())/11648)
    return rows


def verdict(rows):
    opening = rows["0"]["Key"]["pct"]
    final = rows["6000"]["Key"]["pct"]
    decline = opening["D_conflict"]-final["D_conflict"]
    failed = Y.floors(final)
    if decline > 2:
        failed.append("D_conflict")
    if final["DF"] < 60:
        failed.append("DF")
    if J.rate(rows["6000"]["Key"], "paddle") < 70:
        failed.append("paddle")
    crossings = {}
    for method in ("Key", "ForcedF"):
        crossings[method] = next((t for t in TICKS if method in rows[str(t)]
                                  and rows[str(t)][method]["pct"]["DF"] >= 60), None)
    return dict(first=crossings["Key"], forced_first=crossings["ForcedF"], decline=decline,
                failed=failed, passed=not failed)


def readings(folder, repack, record, prior, saved, views, truth, copied, child):
    branches = []
    for j, prefix in enumerate(("", "permanent_")):
        rows = {}
        for i, t in enumerate(TICKS):
            keys = {w: record[w+"_route"][i] for w in (*U.WORLDS, "F")}
            name = f"{prefix}score_{t}.json"
            old = None
            if folder.name == "Full" and t in COMMON:
                old = json.loads((repack/"Cede"/name).read_text())
            row = rows[str(t)] = score(views[j, t], keys, truth, copied, old)
            require(row == json.loads((folder/name).read_text()), f"Different scores {folder.name} {name}")
            row["paddle"] = J.rate(row["Key"], "paddle")
            row["ball"] = J.rate(row["Key"], "ball")
            row["forced_gain"] = (row["ForcedF"]["pct"]["DF"]-row["Key"]["pct"]["DF"] if t else None)
            row.update(D.coverage(prior, record, t))
            initial = saved[j][0][0]
            if t:
                initial = np.vstack([initial, child[0]])
            row.update(A.changes(saved[j][t], (initial,)))
        branches.append(rows)
    live, slow = map(verdict, branches)
    return dict(rows=branches[0], permanent=branches[1], live_decision=live, permanent_decision=slow,
                passed=live["passed"], first=live["first"], permanent_first=slow["first"])


def effects(results):
    contrasts = {}
    for a, b in (("Full", "Values"), ("Values", "Base")):
        contrast = {}
        for branch in ("rows", "permanent"):
            by_tick = {}
            for t in TICKS:
                old, new = (results[name][branch][str(t)] for name in (b, a))
                by_tick[str(t)] = {k: v-old["Key"]["pct"][k] for k, v in new["Key"]["pct"].items()}
                by_tick[str(t)]["forced_DF"] = (new["ForcedF"]["pct"]["DF"]-old["ForcedF"]["pct"]["DF"]
                                                if t else None)
            contrast[branch] = by_tick
        effect = contrast["permanent"]["250"]["DF"]
        contrast.update(change_250=effect, material=abs(effect) >= 5)
        contrasts[a+"_minus_"+b] = contrast
    return contrasts


def audit(out, relative, nearby, repack, vision, discs, letter, parent, cal, arms, workers, replay):
    require(workers > 0 and sorted(arms) == sorted(ARMS), "Expected all matched arms")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    old, prior, hashes, opening = U.inherit(relative, ids)
    prior[prior == 3] = D.IDLE
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    movie, record = selections(out, nearby, repack, parent, cal, discs, old)
    writes = record["writes"]
    saved, costs, devices, seeds = {}, {}, {}, {}
    if replay:
        codec, net = V.initial(vision, "cuda")
    for arm in ARMS:
        folder = out/arm
        costs[arm], devices[arm] = trace(folder, source, relative, movie, record)
        np.testing.assert_array_equal(costs[arm][:43], costs["Full"][:43], strict=True)
        if arm == "Full":
            repeat(repack, costs[arm], folder)
        child = seeds[arm] = seed(arm, H.row(opening[1], 1), base["weights"].numpy()[ids])
        joined = D.blocks(folder, prior, writes, hashes)
        saved[arm] = snapshots(folder, ids, opening, prior, writes, joined, child)
        print(arm, "Verified inherited state, opening step, observations, clocks and promotions",
              int(child[2]), flush=True)
        if replay:
            replay_prefix(codec, net, base, ids, prior, opening, movie, writes, costs[arm],
                          saved[arm], joined, child)
            print(arm, "Independent AdamW replay and checkpoints through tick 1000 verified", flush=True)
    require(len(set(devices.values())) == 1, "Different hardware")
    np.testing.assert_array_equal(costs["Full"][43], costs["Values"][43], strict=True)
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    history, truth["E"] = L.questions(L.substitution())
    nearby_history, truth["F"] = N.questions(N.rule())
    court, targets = J.open_cases()
    copied = Q.court_counts(J.detect(court[:, -1].copy(), targets, {}))
    stride = TICKS[-1]+1
    combined = [{arm*stride+t: saved[name][j][t] for arm, name in enumerate(ARMS) for t in TICKS}
                for j in (0, 1)]
    views = N.forecasts(out, repack, combined, base["weights"].numpy()[ids], model, base, ids, history,
                        nearby_history, court, targets, workers)
    results = {}
    for i, arm in enumerate(ARMS):
        decoded = {(j, t): views[j, i*stride+t] for j in (0, 1) for t in TICKS}
        result = readings(out/arm, repack, record, prior, saved[arm], decoded, truth, copied, seeds[arm])
        results[arm] = result
        print(arm, "First active and permanent crossings, final failures",
              result["first"], result["permanent_first"], result["live_decision"]["failed"], flush=True)
    contrasts = effects(results)
    report = dict(arms=results, end=TICKS[-1], device=devices["Full"], effects=contrasts,
                  passed={name: r["passed"] for name, r in results.items()})
    archive(out/"summary.json", report, False)
    print("Committed paired differences at 250", {k: v["change_250"] for k, v in contrasts.items()},
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "relative", "nearby", "repack", "vision", "discs", "letter", "parent", "cal"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    audit(**vars(parser.parse_args()))
