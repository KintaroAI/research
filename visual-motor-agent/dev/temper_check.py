"""Task 00360. Audit the per-run rate, replacement history and matched six-world outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import buffer_check as H
import competition_check as L
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import fourth_check as J
import nearby_check as N
import packed_check as P
import repack_check as D
import resident_check as R
import synapse_check as Y
import transition_check as T
import twokeys_check as K
import vectors_check as V
import veto_check as Q
import writer_check as W

COLD = 0.000075
REPLAY = 3350
RECORDING = {
    "frames.npy": "33de0dcb7bd01afbe8c1d81c4b6ff01d9d8c535d50006fbdb4cedad35c5aac26",
    "clips.npy": "a17169452f9e424159dd4dc224f868994f8b7ca95f6c9192a6497dd3f6365ed1",
    "loss.npy": "cb4ceb97555ecbc66e434549f4ca612821d376f0facab3d480dfaf828bce57e1",
    "stream.npz": "1d73e0d67916de34b970c19ebc5fe1528f3258e779e06c42c4a960a4d6567468",
}
SELECTION = "4835c8b738c71981b7d6b8edbcd9b642a965d4c50c8970868c11eed744b6b8c7"
EVENTS = "4ee2249e9c35d2bb16e351bd903652c1647694dfba376733b6f75470a24e348b"
TRAIN = "da3f15e2a8da5d1a5362c473ad6beb373ce405322c7d079023e240b7d58d0532"
SUMMARY = "a5291234c96fde1d9cf309e5f4a67c363292eaf23b2fea368b222e9f2100aae5"


def inputs(resident, parent, cal, discs, old, ticks):
    for name, digest in RECORDING.items():
        require(A.digest(resident/name) == digest, "Changed certified inputs "+name)
    movie = np.load(resident/"frames.npy", mmap_mode="r")
    clips = np.load(resident/"clips.npy", mmap_mode="r")
    with np.load(resident/"stream.npz") as f:
        labels = f["labels"]
        np.testing.assert_array_equal(labels, np.repeat(R.order(), R.PERIOD), strict=True)
    n = ticks[-1]
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Different thresholds")
    flags = np.load(resident/"loss.npy")[:n].sum(1) > bounds["thresholds"]["Maximum"]
    record, plans = R.router(old, A.features(clips[:n+28], n), flags, ticks)
    record["writes"] = plans["Replace"]
    known = E.archived(parent/"keys.npz", E.KEYS)
    queries = {w: known[w] for w in ("A", "D", "Discs")}
    for w, stem in (("F", "nearby"), ("E", "letter"), ("Breakout", "breakout")):
        name = stem+"_keys.npy"
        require(A.digest(resident/name) == D.SHA[name], "Changed held-out signatures")
        queries[w] = np.load(resident/name)
    D.lookup(record, queries)
    control = E.archived(resident/"Replace"/"selection.npz", SELECTION)
    require(set(record) == set(control), "Unexpected decision fields")
    for k, v in record.items():
        target = control[k]
        want = target[:len(v)] if target.ndim else target
        if k in ("sums", "similarity", "threshold"):
            np.testing.assert_allclose(v, want, rtol=1.e-6, atol=1.e-7, strict=True, err_msg=k)
        else:
            np.testing.assert_array_equal(v, want, strict=True, err_msg=k)
    return movie, labels, record, control


def rates(writes, cold):
    """Classify a whole uninterrupted span by the cold flag of its first step only."""
    slow = np.zeros(len(writes), bool)
    starts = np.zeros(len(writes), bool)
    for a, b, _ in H.spans(writes, R.IDLE):
        starts[a] = True
        slow[a:b] = cold[a]
    require(cold.dtype == bool and cold.shape == writes.shape and not cold[~starts].any(),
            "Unexpected cold flag within a run or on an idle step")
    return slow


def trace(folder, resident, repack, source, movie, ticks, record, control, events):
    writes = record["writes"]
    n = len(writes)
    expected = dict(arm="Replace", source=source, seed=R.SEED, saves=list(ticks),
                    resume_sha256=A.digest(repack/"Cede"/"48000.npz"), source_arm="Cede",
                    lr=A.LR, cold_lr=COLD, block=H.BLOCK, private=15808, shared=2683392)
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"torch", "cuda", "device"}
            and all(info[k] == v for k, v in expected.items()), "Different trial settings")
    with np.load(folder/"selection.npz") as f:
        require(set(f) == set(control), "Different selection fields")
        for k, v in control.items():
            target = v[:len(record[k])] if v.ndim else v
            np.testing.assert_array_equal(f[k], target, strict=True, err_msg=k)
    old = E.archived(resident/"Replace"/"events.npz", EVENTS)
    for k, v in events.items():
        np.testing.assert_array_equal(v, old[k][:n], strict=True)
    expected_rates = rates(writes, events["cold"])
    np.testing.assert_array_equal(np.load(folder/"cold_rate.npy"), expected_rates, strict=True)
    previous = E.archived(resident/"Replace"/"training.npz", TRAIN)
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Incorrect training fields")
        raw = hashlib.sha256(movie[:n+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(raw, np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], writes, strict=True)
        np.testing.assert_array_equal(writes, previous["chosen"][:n], strict=True)
        costs = f["losses"]
    require(costs.shape == (n, 2) and costs.dtype == np.float32 and np.isfinite(costs).all()
            and (costs[writes == R.IDLE] == -1).all() and (costs[writes < R.IDLE] >= 0).all(),
            "Invalid training losses")
    # Losses preceding and including the first cold observation are computed before the rate change.
    first = int(np.flatnonzero(expected_rates)[0])
    np.testing.assert_array_equal(costs[:first+1], previous["losses"][:first+1], strict=True)
    require(not np.array_equal(costs[first+1], previous["losses"][first+1]),
            "First cold update did not affect next prediction")
    return costs, expected_rates, info["device"]


def replay_prefix(codec, net, base, ids, prior, opening, movie, writes, costs, saved,
                  hashes, values, cold, points):
    """Rebuild all updates through the first warm return after two cold activations."""
    n = len(prior)
    ledger = H.ledger(prior, R.IDLE)
    trajectory = {ledger["pending"]: opening[2]}
    short = writes[:REPLAY]
    joined = np.r_[prior, short]

    def confirmed(j, when):
        if when in trajectory:
            return trajectory[when]
        require(when == ledger["confirmed"][j], "Unaccounted promotion")
        if j not in (1, 3):
            return opening[1][0][j], None, None
        return D.row(opening[1], j, [1, 3])

    visited = []
    for a, b, slot in H.spans(short, R.IDLE):
        if not a:
            require(slot == ledger["active"] and not cold[a], "Inherited writer changed")
            point = D.row(opening[0], slot, [1, 3])
        else:
            when = H.ledger(joined[:n+a], R.IDLE)["confirmed"][slot]
            point = confirmed(slot, when)
            if cold[a]:
                point = point[0], np.zeros((2, len(ids)), np.float32), np.int64(0)
            require(point[1] is not None, "Warm activation missing moments")
        visited.append(bool(cold[a]))
        lr = COLD if cold[a] else A.LR
        cuts = {t-n for t in values if n+a < t <= n+b} | {b}
        if a < 500 <= b:
            cuts.add(500)
        for end in sorted(cuts):
            v, m, loss = P.replay(codec, net, base, ids, point, movie[a:end+31].copy(), lr)
            np.testing.assert_array_equal(loss, costs[a:end], strict=True)
            point = trajectory[n+end] = v, m, np.int64(point[2]+end-a)
            if n+end in values:
                np.testing.assert_array_equal(H.digest(*point), hashes[n+end], strict=True)
                R.verify_value(v, values[n+end])
            a = end
    require(visited == [False, True, True, False], "Expected inherited, cold, cold, warm runs")
    for t in (500, 3000):
        p = H.ledger(joined[:n+t], R.IDLE)
        for j in range(4):
            point = confirmed(j, p["confirmed"][j])
            for ix, name in enumerate(("visible", "resident")):
                owner = points[t][name]
                expected = trajectory[n+t] if not ix and p["active"] == j else point
                if j in owner:
                    T.equal_state(D.row(saved[ix][t], j, owner), expected)
                else:
                    np.testing.assert_array_equal(saved[ix][t][0][j], expected[0], strict=True)
        if p["pending"] is not None:
            T.equal_state(saved[2][t], trajectory[p["pending"]])


def late(rows, times):
    if not times:
        return None
    values = [rows[t]["paddle"] for t in times]
    ball = [rows[t]["Key"]["ball"] for t in times]
    return dict(worst=min(values), mean=sum(values)/len(values), worst_tick=int(times[values.index(min(values))]),
                ball=[r["hits"] for r in ball], eligible=[r["n"] for r in ball])


def contrast(result, control, ticks):
    times = [str(t) for t in ticks if t >= 24000]
    comparison = {}
    for part in ("rows", "permanent"):
        old, current = control[part], result[part]
        diff = {}
        for tick in ticks:
            t = str(tick)
            a, b = old[t], current[t]
            require(a["Key"]["choice"] == b["Key"]["choice"], "Different read assignments")
            diff[t] = {k: v-a["Key"]["pct"][k] for k, v in b["Key"]["pct"].items()}
            diff[t].update(paddle=b["paddle"]-a["paddle"], ball=b["ball"]-a["ball"])
        original, new = late(old, times), late(current, times)
        change = dict(shift=diff, original=original, current=new)
        if times:
            change.update(mean_gain=new["mean"]-original["mean"], worst_gain=new["worst"]-original["worst"],
                          trade=original["mean"]-new["mean"] > 2)
        comparison[part] = change
    return comparison


def audit(out, resident, repack, vision, discs, letter, parent, cal, arms, workers, replay):
    require(workers > 0 and tuple(arms) == ("Replace",), "Expected one Replace arm")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    folder = out/"Replace"
    with np.load(folder/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, R.LENGTH), "Unexpected horizon")
    ticks = tuple(t for t in L.SAVES if t <= end)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    old, prior, opening, hashes = R.inherit(repack, ids)
    movie, labels, record, control = inputs(resident, parent, cal, discs, old, ticks)
    writes = record["writes"]
    logs, points, joined, values = R.events(folder, prior, writes, ticks, opening, hashes)
    costs, cold, device = trace(folder, resident, repack, source, movie, ticks, record, control, logs)
    saved = R.snapshots(folder, ids, ticks, opening, prior, writes, joined, values, points)
    print("Verified assignments, rates, optimizer ownership and promotions", int(cold.sum()), flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
        replay_prefix(codec, net, base, ids, prior, opening, movie, writes, costs, saved, joined,
                      values, cold, points)
        print("Independent AdamW replay through", REPLAY, "verified both cold and warm runs", flush=True)
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    etape, etruth = L.questions(L.substitution())
    ftape, ftruth = N.questions(N.rule())
    court, targets = J.open_cases()
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth.update(E=etruth, F=ftruth)
    copied = Q.court_counts(J.detect(court[:, -1].copy(), targets, {}))
    views = N.forecasts(out, repack, saved, base["weights"].numpy()[ids], model, base, ids,
                        etape, ftape, court, targets, workers)
    result = R.summarize(folder, repack, ticks, record, prior, writes, labels, saved, views,
                         truth, copied, logs, points)
    require(end == 6000 or result["proceed"], "Incorrect continuation")
    report = resident/"summary.json"
    require(A.digest(report) == SUMMARY, "Wrong comparison archive")
    baseline = json.loads(report.read_text())["arms"]["Replace"]
    if end == R.LENGTH:
        for name in ("coverage", "mixed", "pure", "visits", "inherited_tail", "access",
                     "cold", "evictions", "cold_by_slot", "evicted_by_slot"):
            require(result[name] == baseline[name], "Changed access "+name)
    comparison = contrast(result, baseline, ticks)
    result.update(cold_steps=int(cold.sum()), warm_steps=int(((writes < R.IDLE) & ~cold).sum()),
                  cold_by_writer=np.bincount(writes[cold], minlength=4).tolist(),
                  warm_lr=A.LR, cold_lr=COLD, advance=result["advance"] and result["permanent_accuracy"])
    summary = dict(arms={"Replace": result}, end=end, device=device, block=H.BLOCK, comparison=comparison,
                   proceed=result["proceed"], advance=result["advance"],
                   trade=any(branch["trade"] for branch in comparison.values()) if end == R.LENGTH else None)
    archive(out/"summary.json", summary, False)
    print("Advance, live failures, permanent failures, trade", result["advance"], result["failed"],
          result["permanent_failed"], summary["trade"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "resident", "repack", "vision", "discs", "letter", "parent", "cal"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=("Replace",), required=True)
    audit(**vars(parser.parse_args()))
