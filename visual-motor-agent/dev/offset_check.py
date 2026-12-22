"""Task 00350. Confirm offset snapshots against the unchanged Jitter trajectory."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import bound_check as B
import buffer_check as H
import competition_check as C
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import fresh_check as L
import interleave_check as I
import packed_check as P
import return_check as R
import synapse_check as Y
import transition_check as T
import vectors_check as V
import veto_check as Q
import writer_check as W

OFFSET = 8
CLIP = "ce28caa1401f9fea00b3a6dc4e9e44c06c32dca304697e3ffe0bb8a330a4bd02"
STREAM = "c4fc848b817168686d207f52a93d2c7e9d1429b609e23030ff3a2ed2246e9e78"
SELECT = "d4fe00551aefd04d0d95e50e1f54645222bb6b99ea721a0f58b8c683d7689128"
TRACE = "8142ce540085bb4f993f543c7277a678bd565b2df274216723b81de574f396e5"
METRICS = ("D", "E", "Discs", "poison", "joint")


def ledger(writes, n=3):
    """Classify writes at any stopping time by complete 32-update intervals."""
    status = np.full(len(writes), H.SKIP, np.uint8)
    confirmed = [None]*n
    active, run, pending = n, 0, None
    ticks, slots = [], []
    for a, b, j in H.spans(writes, n):
        ends = range(a+OFFSET, b+1, H.BLOCK)
        ticks.extend(ends)
        slots.extend([j]*len(ends))
        blocks, remaining = divmod(b-a, H.BLOCK)
        kept = (blocks-1)*H.BLOCK+OFFSET if blocks else 0
        if kept:
            confirmed[j] = a+kept
        status[a:a+kept] = H.STORED
        status[a+kept:b] = H.LIVE if b == len(writes) else H.DISCARDED
        if b == len(writes):
            active, run = j, b-a
            if remaining >= OFFSET:
                pending = ends[-1]
    return dict(status=status, confirmed=confirmed, active=active, run=run, pending=pending,
                tick=np.array(ticks, np.int64), slot=np.array(slots, np.uint8))


def assignments(record):
    raw = record["chosen"]
    applied = np.full(len(raw), 3, np.uint8)
    for a, b, key in H.spans(np.where(raw == 255, 4, raw).astype(np.uint8), 4):
        if record["requests"][a]:
            require(not record["held"][a] and a >= 31 and record["held"][a-31:a].all(),
                    "Invalid initial confirmation")
            start = a
        else:
            start = a+31
        applied[start:b] = record["mapping"][-1, key]
    require((applied <= 3).all() and (applied[:62] == 3).all(), "Incomplete first history")
    return applied


def trace(folder, prior, source, ticks, movie):
    record = E.archived(prior/"selection.npz", SELECT)
    end = ticks[-1]
    record = {k: x[:end if len(x) == 48000 else len(ticks)] for k, x in record.items()}
    with np.load(folder/"selection.npz") as f:
        require(set(f) == set(record), "Unexpected router fields")
        for k, x in record.items():
            np.testing.assert_array_equal(f[k], x, strict=True, err_msg=k)
    np.testing.assert_array_equal(record["ticks"], np.array(ticks, np.int64), strict=True)
    expected = dict(arm="Offset", source=source, source_arm="Base", seed=348, block=H.BLOCK, offset=OFFSET,
                    saves=list(ticks), resume_sha256=source["sha256"], private=15808,
                    shared=2683392, lr=A.LR)
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"device", "torch", "cuda"}
            and all(info[k] == v for k, v in expected.items()), "Wrong training metadata")
    writes = assignments(record)
    control = E.archived(prior/"training.npz", TRACE)
    np.testing.assert_array_equal(writes, control["chosen"][:end], strict=True)
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Wrong update fields")
        data = hashlib.sha256(movie[31:end+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(data, np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], writes, strict=True)
        costs = f["losses"]
    require(costs.shape == (end, 2) and costs.dtype == np.float32 and np.isfinite(costs).all()
            and (costs[writes == 3] == -1).all() and (costs[writes < 3] >= 0).all(),
            "Invalid training costs")
    # Rollback cannot affect any slot until after its first uninterrupted run.
    seen = set()
    for a, b, j in H.spans(writes, 3):
        if j not in seen:
            np.testing.assert_array_equal(costs[a:b], control["losses"][a:b], strict=True)
            seen.add(j)
    return record, writes, costs, info["device"]


def blocks(folder, writes):
    plan = ledger(writes)
    with np.load(folder/"blocks.npz") as f:
        require(set(f) == {"tick", "slot", "sha256"}, "Wrong block archive")
        for k in ("tick", "slot"):
            np.testing.assert_array_equal(f[k], plan[k], strict=True)
        hashes = f["sha256"]
    require(hashes.shape == (len(plan["tick"]), 32) and hashes.dtype == np.uint8, "Wrong block hashes")
    return dict(zip(plan["tick"].tolist(), hashes, strict=True))


def pending_state(path, plan, steps, hashes, size):
    with np.load(path) as f:
        require(set(f) == {"active", "run", "values", "moments", "step"}, "Wrong pending fields")
        for name in ("active", "run"):
            np.testing.assert_array_equal(f[name], np.int64(plan[name]), strict=True)
        v, m, clock = f["values"], f["moments"], f["step"]
    require(v.shape == (size,) and m.shape == (2, size) and v.dtype == m.dtype == np.float32
            and clock.shape == () and clock.dtype == np.int64 and np.isfinite(v).all()
            and np.isfinite(m).all() and (m[1] >= 0).all(), "Invalid pending state")
    t = plan["pending"]
    if t is None:
        require(not v.any() and not m.any() and not clock, "Pending record survived promotion or reset")
    else:
        expected = steps[plan["active"]]+(OFFSET if plan["run"] < H.BLOCK else H.BLOCK)
        require(clock == expected, "Wrong pending clock")
        np.testing.assert_array_equal(H.digest(v, m, clock), hashes[t], strict=True)
    return v, m, np.int64(clock)


def snapshots(folder, ticks, ids, initial, writes, hashes):
    visible, slow, pending = {}, {}, {}
    for t in ticks:
        plan = ledger(writes[:t])
        status = plan["status"]
        steps = initial[2]+np.bincount(writes[:t][status == H.STORED], minlength=3)
        current = steps+np.bincount(writes[:t][status == H.LIVE], minlength=3)
        visible[t] = H.state(folder/f"{t}.npz", ids, current)
        slow[t] = H.state(folder/f"slow_{t}.npz", ids, steps)
        pending[t] = pending_state(folder/f"pending_{t}.npz", plan, steps, hashes, len(ids))
        for j, when in enumerate(plan["confirmed"]):
            if when is None:
                T.equal_state(H.row(slow[t], j), H.row(initial, j))
            else:
                np.testing.assert_array_equal(H.digest(*H.row(slow[t], j)), hashes[when], strict=True)
            if j != plan["active"]:
                T.equal_state(H.row(visible[t], j), H.row(slow[t], j))
        if plan["pending"] == t:
            T.equal_state(H.row(visible[t], plan["active"]), pending[t])
    return visible, slow, pending


def replay_prefix(codec, net, base, ids, initial, movie, writes, costs, saved, hashes):
    visible, slow, pending = saved
    times = (500, 1000)
    trajectory = {}
    for a, b, j in H.spans(writes[:1000], 3):
        prior = ledger(writes[:a])["confirmed"][j]
        start = H.row(initial, j) if prior is None else trajectory[prior]
        stops = {t for t in hashes if a < t <= b} | {t for t in times if a < t <= b} | {b}
        lo = a
        for hi in sorted(stops):
            vals, moments, loss = P.replay(codec, net, base, ids, start, movie[lo:hi+31].copy(), A.LR)
            np.testing.assert_array_equal(loss, costs[lo:hi], strict=True)
            start = trajectory[hi] = vals, moments, np.int64(start[2]+hi-lo)
            if hi in hashes:
                np.testing.assert_array_equal(H.digest(*start), hashes[hi], strict=True)
            lo = hi
    for t in times:
        record = ledger(writes[:t])
        for j, when in enumerate(record["confirmed"]):
            expected = H.row(initial, j) if when is None else trajectory[when]
            T.equal_state(H.row(slow[t], j), expected)
            T.equal_state(H.row(visible[t], j), trajectory[t] if j == record["active"] else expected)
        if record["pending"] is not None:
            T.equal_state(pending[t], trajectory[record["pending"]])


def visits(labels, writes):
    """Assign permanent updates to the windows where their gradients were computed."""
    status = ledger(writes)["status"]
    edges = np.r_[0, 1+np.flatnonzero(np.diff(labels)), len(labels)]
    rows, lengths = [], {}
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        lo, hi = int(a), int(b)
        pure = slice(lo+31, hi)
        part = H.counts(status[pure])
        mixed = H.counts(status[lo if lo else 31:lo+31])
        by_end = int((ledger(writes[:hi])["status"][pure] == H.STORED).sum())
        rows.append(dict(start=lo+1, end=hi, duration=hi-lo, world=R.WORLDS[labels[lo]],
                         mixed=mixed, by_end=by_end, delayed=part["committed"]-by_end, **part))
        group = lengths.setdefault(str(hi-lo), dict(visits=0, zero=0, zero_by_end=0, pure=0, mixed=0))
        group["visits"] += 1
        group["zero"] += int(not part["committed"])
        group["zero_by_end"] += int(not by_end)
        group["pure"] += part["committed"]
        group["mixed"] += mixed["committed"]
    require(sum(d["pure"]+d["mixed"] for d in lengths.values()) == H.counts(status)["committed"],
            "Incomplete window accounting")
    return rows, lengths


def gate(writes, labels, pct):
    _, counts = visits(labels[:16000], writes[:16000])
    short = counts["96"]
    return (short["zero"] < short["visits"] and not any(g["mixed"] for g in counts.values())
            and min(pct["D"], pct["E"]) >= 30 and pct["Discs"] >= 40)


def compare(rows, control, lengths, sustained):
    retained = lengths["96"]["visits"]-lengths["96"]["zero"]
    clean = not any(x["mixed"] for x in lengths.values())
    late = [str(t) for t in range(24000, 48001, 4000)]
    means, delta = {}, {}
    if "48000" in rows:
        for name, table in (("Jitter", control), ("Offset", rows)):
            means[name] = {k: float(np.mean([table[t]["Key"]["pct"][k] for t in late]))
                           for k in table[late[0]]["Key"]["pct"]}
        delta = {k: v-means["Jitter"][k] for k, v in means["Offset"].items()}
    within = bool(delta) and all(delta[k] >= -1 for k in METRICS)
    return dict(short=retained, clean=clean, means=means, delta=delta, within=within,
                advance=retained >= 10 and clean and sustained and within)


def summarize(rows, visible, record, writes, labels, ticks, control):
    labels = labels[:len(writes)]
    raw = record["chosen"]
    slots = L.mapped(raw, record["mapping"][-1])
    report = R.summarize(rows, visible, dict(record, chosen=slots), writes, labels, ticks)
    for t in ticks:
        plan = ledger(writes[:t])
        r = rows[str(t)]
        r.update(H.counts(plan["status"]), active=plan["active"], run=plan["run"],
                 blocks=len(plan["tick"]), warmup=min(t, 31), held=int(record["held"][:t].sum()),
                 requests=int(record["requests"][:t].sum()))
        r["refusals"] -= r["warmup"]+r["held"]
    status = plan["status"]
    pure = L.pure_windows(labels)
    require(labels[0] == 3, "Jitter must open on E")
    for k in ("total", "refused"):
        report["coverage"]["E"][k] -= 31
    for i, w in enumerate((*R.WORLDS, "mixed")):
        rows_ = pure & (labels == i) if i < 4 else ~pure & (np.arange(len(labels)) >= 31)
        detail = report["coverage"][w]
        detail.update(H.counts(status[rows_]), held=int(record["held"][rows_].sum()))
        detail["refused"] -= detail["held"]
        require(detail["total"] == int(rows_.sum()) and detail["updates"] ==
                detail["committed"]+detail["discarded"]+detail["live"], "Invalid coverage")
    by_visit, lengths = visits(labels, writes)
    proceed = gate(writes, labels, rows["16000"]["Key"]["pct"])
    require(len(writes) == 16000 or proceed, "Full run missed shorter gate")
    report.update(**H.counts(status), **L.allocation(record, labels, writes), visits=by_visit,
                  by_duration=lengths, blocks=len(plan["tick"]), warmup=31,
                  refusals=rows[str(ticks[-1])]["refusals"], proceed=proceed)
    report.update(compare(rows, control, lengths, report["sustained"]))
    return report


def audit(out, interleave, letter, vision, discs, workers, replay):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    folder, prior = out/"Offset", interleave/"Jitter"
    with np.load(folder/"training.npz") as f:
        end = len(f["chosen"])
    require(workers > 0 and end in (16000, 48000), "Unexpected duration or worker count")
    ticks = tuple(t for t in I.SAVES if t <= end)
    movie = Q.arrays(prior, {"frames": CLIP})["frames"]
    labels = E.archived(prior/"stream.npz", STREAM)["labels"]
    base, source = V.original(discs, 960000)
    require(json.loads((letter/"Steady"/"info.json").read_text())["source"] == source,
            "Different base predictor")
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    initial = (np.repeat(base["weights"].numpy()[None, ids], 3, axis=0),
               np.repeat(base["moments"].numpy()[:, ids][None], 3, axis=0),
               np.full(3, base["updates"], np.int64))
    record, writes, costs, device = trace(folder, prior, source, ticks, movie)
    hashes = blocks(folder, writes)
    saved = snapshots(folder, ticks, ids, initial, writes, hashes)
    visible = saved[0]
    # Until the first reset, live predictions must coincide with the original trajectory.
    for t in (0, 500, 1000, 2000):
        with np.load(prior/f"{t}.npz") as f:
            for k, value in zip(("values", "moments", "steps"), visible[t], strict=True):
                np.testing.assert_array_equal(value, f[k], strict=True)
    print("Verified assignments, initial losses, offset promotions and snapshots", flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
        replay_prefix(codec, net, base, ids, initial, movie, writes, costs, saved, hashes)
        print("Independent AdamW replay matched through 1000", flush=True)
    histories, etruth = C.questions(C.substitution())
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth["E"] = etruth
    decoded = R.predictions(out, {"Offset": prior}, model, base, ids, {"Offset": visible},
                            ticks, histories, workers)
    rows = B.readings(folder, ticks, visible, record, decoded, truth)
    if end == 48000:
        control = {str(t): json.loads((prior/f"score_{t}.json").read_text()) for t in ticks}
        for t in ("0", "500", "1000", "2000"):
            require(control[t] == rows[t], "Different open scores before first reset")
    else:
        control = {}
    I.diagnostic(rows, record, visible, decoded, truth, ticks)
    report = summarize(rows, visible, record, writes, labels, ticks, control)
    result = dict(arms={"Offset": report}, end=end, block=H.BLOCK, offset=OFFSET, device=device,
                  proceed=report["proceed"], advance=report["advance"])
    archive(out/"summary.json", result, False)
    print("Short visits retained, no mixed commits, mean changes", report["short"], report["clean"],
          report["delta"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "interleave", "letter", "vision", "discs"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    audit(**vars(parser.parse_args()))
