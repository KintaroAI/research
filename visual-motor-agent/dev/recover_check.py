"""Task 00375. Audit one unmarked return to chronological motion after shuffled groups."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import bound_check as B
import buffer_check as H
import cede_check as C
import circuit_check as U
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import fourth_check as J
import motiongate_check as M
import packed_check as P
import relative_check as R
import scramble_check as S
import shuffles_check as G
import smooth_check as X
import spread_check as L
import synapse_check as Y
import transition_check as T
import twice_check as Z
import vectors_check as V
import veto_check as Q
import writer_check as W

TICKS = (0, 500, 3000, 4096, 4596, 6000, 7096, 10096)
JOIN = 4096
END = TICKS[-1]
PAD = 16
GROUPS = "5efe5617552fc266e8d43a4c903f28a0b5ab4ffd7207708e663cd1eae96d32a7"
CONTROL = "a1929556a17aaaf18e59788246b2451cc233bfdf0b8b4528aedc9eea36085a4a"
SOURCE = "d2fcbb3d0628f181dd6c68610f1f17be780238412daebea384219b336b462fb1"


def order():
    result = np.r_[X.chunk_order(), np.arange(JOIN, END, dtype=np.int64)]
    np.testing.assert_array_equal(np.sort(result), np.arange(END, dtype=np.int64), strict=True)
    return result


def recording(out, cede, smooth, model, workers):
    require(A.digest(cede/"frames.npy") == S.SOURCE["frames"] and A.digest(cede/"stream.npz") == SOURCE,
            "Changed chronological tape")
    require(tuple(A.digest(smooth/"Chunks"/k) for k in X.FILES[:-1]) == Z.P.CHUNKS,
            "Changed permutation control")
    raw = np.load(cede/"frames.npy", mmap_mode="r")
    frames = np.load(out/"frames.npy", mmap_mode="r")
    sequence = order()
    with np.load(out/"stream.npz") as f, np.load(cede/"stream.npz") as prior:
        require(set(f) == {"order", "success"}, "Wrong observation metadata")
        np.testing.assert_array_equal(f["order"], sequence, strict=True)
        np.testing.assert_array_equal(f["success"], prior["success"][sequence], strict=True)
    require(frames.shape == (31+END+PAD, 64, 64), "Wrong padded length")
    np.testing.assert_array_equal(frames[:31], raw[:31], strict=True)
    np.testing.assert_array_equal(frames[31:-PAD], raw[sequence+31], strict=True)
    np.testing.assert_array_equal(frames[-PAD:], np.repeat(frames[-PAD-1:-PAD], PAD, axis=0), strict=True)
    # The two recordings use the same encoding and padding batch dimensions.
    require((END, PAD) == (G.LENGTH, G.EXTRA), "Wrong encoding batch sizes")
    clips, losses = G.observations(out, model, frames, workers)
    movie = frames[:-PAD]
    for name, current in (("frames", movie), ("clips", clips), ("loss", losses)):
        old = np.load(smooth/"Chunks"/(name+".npy"), mmap_mode="r")
        np.testing.assert_array_equal(old, current[:len(old)], strict=True)
    return movie, clips, losses


def prefix(twice, folder):
    path = twice/"Chunks"/"selection.npz"
    require(A.digest(path) == GROUPS, "Changed decision screen")
    with np.load(path) as old, np.load(folder/"selection.npz") as record:
        for k, x in old.items():
            np.testing.assert_array_equal(record[k][:len(x)], x, strict=True, err_msg=k)


def opportunities(tests, requests):
    """A 32-request test ending at t uses a union of 63 source frames ending at t."""
    _, runs = Z.waiting(requests, tests)
    singles, simultaneous = [], []
    for r in tests:
        t = r["last"]
        require(t-r["first"] == 31, "Bad block size")
        r["ordered"] = t-JOIN
        r["ordered_only"] = t-JOIN >= 63
        r["both_ordered"] = bool(r["ordered_only"] and (r["strict"] or t-JOIN >= 95))
        r["shuffled"] = t <= JOIN
        r["mixed"] = sum(i <= 31 or JOIN < i <= JOIN+31 for i in range(t-31, t+1))
        if (r["strict"] or r["qualifies"]) and not r["ordered_only"]:
            singles.append(t)
        if r["accepted"]:
            simultaneous.append(t)
    require(len(simultaneous) <= 1, "Multiple releases")
    return dict(tests=tests, opportunities=len(tests), runs=runs, early_single=singles,
                shuffled_single=sum(t <= JOIN for t in singles), rejected=sum(r["rejected"] for r in tests),
                pure_release=bool(simultaneous and tests[-1]["ordered_only"]),
                both_ordered=bool(simultaneous and tests[-1]["both_ordered"]))


def access(record, before):
    """Separate original keys from the court key that reuses raw index one."""
    w, chosen = record["writes"], record["chosen"]
    n = len(w)
    tick = np.arange(1, n+1)
    after = np.cumsum(record["cede"]) > 0
    accepted = chosen != Q.REFUSE
    frozen = after & (chosen == 0)
    new = after & (chosen == 1)
    previous = accepted & ~frozen & ~new
    ordered = tick > JOIN+31
    mixed = (tick <= 31) | ((tick > JOIN) & ~ordered)
    stored = H.ledger(np.r_[before, w], 3)["status"]
    status = stored[len(before):]
    wrong = ~ordered | (w != 0) | ~after

    def count(sel):
        def slots(x):
            return np.bincount(w[sel & x], minlength=4)[:3].tolist()
        return dict(total=int(sel.sum()), accepted=int((sel & accepted).sum()),
                    old_keys=np.bincount(chosen[sel & previous], minlength=4).tolist(),
                    new_key=int((new & sel).sum()), fixed=int((frozen & sel).sum()),
                    writes=slots(w < 3), retained=slots(status == H.STORED),
                    unsafe=int((sel & wrong & (status == H.STORED)).sum()), **H.counts(status[sel]))

    inherited = H.ledger(before, 3)["status"] == H.LIVE
    return dict(incoming=count(tick <= 31), shuffled=count((tick <= JOIN) & ~mixed),
                transition=count((tick > JOIN) & mixed), ordered=count(ordered), mixed=count(mixed),
                total=count(np.ones(n, bool)), inherited=H.counts(stored[:len(before)][inherited]))


def key_counts(record, flags):
    """Check every count and high-error count after accounting for the two-key merge."""
    slots = record["chosen"]
    c, h = (record[k][0].copy() for k in ("counts", "high"))
    released = False
    for index, end in enumerate(record["ticks"][1:], 1):
        start = record["ticks"][index-1]
        for t in range(start, end):
            if record["cede"][t]:
                released = True
                for a in (c, h):
                    a[0] += a[1]
                    a[1] = 0
            if slots[t] != Q.REFUSE and (slots[t] != 0 or not released):
                c[slots[t]] += 1
                h[slots[t]] += flags[t]
        for k, v in (("counts", c), ("high", h)):
            np.testing.assert_array_equal(v, record[k][index], strict=True)


def trace(folder, source, resume, movie, record):
    expected = dict(arm="Cede", source=source, source_arm="Empty", seed=371, block=H.BLOCK,
                    saves=list(TICKS), resume_sha256=resume, private=15808, shared=2683392, lr=A.LR)
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"device", "torch", "cuda"}
            and all(info[k] == v for k, v in expected.items()), "Wrong settings")
    C.K.selection(folder/"selection.npz", record)
    writes = record["writes"]
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Wrong update fields")
        raw = np.frombuffer(hashlib.sha256(movie).digest(), np.uint8)
        np.testing.assert_array_equal(f["sha256"], raw, strict=True)
        np.testing.assert_array_equal(f["chosen"], writes, strict=True)
        costs = f["losses"]
    require(costs.shape == (END, 2) and costs.dtype == np.float32 and np.isfinite(costs).all()
            and (costs[writes == 3] == -1).all() and (costs[writes < 3] >= 0).all(), "Bad write trace")
    return costs, info["device"]


def replay_all(codec, net, base, ids, reference, before, opening, movie, writes, costs, saved,
               hashes, event):
    """Use ordinary per-parameter AdamW on every real update, with explicit rollback."""
    n = len(before)
    initial = H.ledger(before, 3)
    joint = np.r_[before, writes]
    trajectory = {initial["pending"]: opening[2]}

    def state(j, t, when):
        if j == 0 and t >= event and (when is None or when < n+event):
            return reference
        if when in trajectory:
            return trajectory[when]
        require(when == initial["confirmed"][j], "Unknown optimizer history")
        return H.row(opening[1], j)

    replayed = 0
    for a, b, j in H.spans(writes, 3):
        if not a and j == initial["active"]:
            point = H.row(opening[0], j)
        else:
            when = H.ledger(joint[:n+a], 3)["confirmed"][j]
            point = state(j, a+1, when)
        if a+1 == event:
            require(j == 0, "Wrong transfer")
            T.equal_state(point, reference)
        stops = {k-n for k in hashes if n+a < k <= n+b} | {b}
        stops.update(t for t in TICKS if a < t <= b)
        for t in sorted(stops):
            v, m, loss = P.replay(codec, net, base, ids, point, movie[a:t+31].copy(), A.LR)
            np.testing.assert_array_equal(loss, costs[a:t], strict=True)
            point = trajectory[n+t] = v, m, np.int64(point[2]+t-a)
            if n+t in hashes:
                np.testing.assert_array_equal(H.digest(*point), hashes[n+t], strict=True)
            replayed += t-a
            a = t
    require(replayed == (writes < 3).sum(), "Missing update")
    for t in TICKS[1:]:
        plan = H.ledger(joint[:n+t], 3)
        for j, when in enumerate(plan["confirmed"]):
            slow = state(j, t, when)
            T.equal_state(H.row(saved[1][t], j), slow)
            live = trajectory[n+t] if plan["active"] == j else slow
            T.equal_state(H.row(saved[0][t], j), live)
        if plan["pending"] is not None:
            T.equal_state(saved[2][t], trajectory[plan["pending"]])
    return replayed


def verdict(event, evidence, tally, row, permanent):
    safe = bool(event is not None and event > JOIN and evidence["pure_release"]
                and not tally["total"]["unsafe"])
    timely = bool(event is not None and 1 <= event-JOIN <= 500)
    learned = bool(tally["ordered"]["retained"][0] > 0 and row["passed"])
    return dict(safe=safe, timely=timely, learned=learned, ordered_tick=event-JOIN if event else None,
                permanent_passed=permanent["passed"], advance=safe and timely and learned)


def context(isolate):
    require(A.digest(isolate/"summary.json") == CONTROL, "Different original run")
    r = json.loads((isolate/"summary.json").read_text())["arms"]["Cede"]
    rows = {}
    for t in (0, 500, 3000, 6000):
        entry = r["rows"][str(t)]
        measured = json.loads((isolate/"Cede"/f"score_{t}.json").read_text())
        require(measured["Key"] == entry["Key"], "Different original scores")
        rows[str(t)] = dict(Key=entry["Key"], paddle=entry["paddle"], ball=entry["ball"],
                            committed=entry["committed"])
    return dict(cede=r["cede"], rows=rows)


def score(out, fresh, isolate, model, base, ids, reference, history, court, targets, saved,
          record, before, event, truth, workers):
    # One synthetic index for the terminal slow state. The release is already complete.
    terminal = END+1
    combined = dict(saved[0])
    combined[terminal] = saved[1][END]
    checked = M.forecasts(out, fresh, model, base, ids, reference, history, court, targets,
                          combined, (*TICKS, terminal), event, workers)
    copied = Q.court_counts(J.detect(court[:, -1].copy(), targets, {}))
    folder = out/"Cede"
    live = R.summarize(folder, record, checked, truth, copied, saved[0], before, TICKS)
    rows = live["rows"]
    keys = {w: record[w+"_route"][-1] for w in C.WORLDS}
    slow = C.scores(checked["Cede", terminal], keys, truth, copied)
    require(slow == json.loads((folder/f"permanent_score_{END}.json").read_text()), "Bad permanent forecast")
    slow["paddle"], slow["ball"] = (J.rate(slow["Key"], k) for k in ("paddle", "ball"))
    slow["failed"] = Y.floors(slow["Key"]["pct"])
    slow["passed"] = not slow["failed"] and slow["paddle"] >= 70
    original = context(isolate)
    require(rows["0"]["Key"] == original["rows"]["0"]["Key"], "Wrong opening forecast")
    for t in TICKS:
        rows[str(t)]["chronological"] = max(t-JOIN, 0)
    return rows, slow, original


def audit(out, vision, discs, fresh, cede, cal, smooth, twice, isolate, letter, veto, parent,
          workers, replay, arms):
    require(tuple(arms) == ("Cede",) and workers > 0, "Expected one Cede arm")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    folder = out/"Cede"
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    reference = base["weights"].numpy()[ids], base["moments"].numpy()[:, ids], np.int64(base["updates"])
    old, before, hashes, opening = C.inherit(fresh, ids)
    resume = A.digest(fresh/"Empty"/"48000.npz")
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    movie, clips, losses = recording(out, cede, smooth, model, workers)
    watched, targets = U.court_questions()
    overlap = U.duplicates(movie, U.questions(watched))
    require(not any(overlap.values()), "Repeated open history")
    print("Verified chronological seam, every input, probe and open-history exclusion", flush=True)
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Wrong threshold")
    flags = losses.sum(1) > bounds["thresholds"]["Maximum"]
    record, tests = Z.route(movie, A.features(clips, END), flags, old, TICKS)
    prefix(twice, folder)
    key_counts(record, flags)
    event = C.release(record)
    evidence = opportunities(tests, record["requests"])
    tally = access(record, before)
    require(event and evidence["pure_release"] and not tally["total"]["unsafe"], "Failed preflight")
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    cases, history, etruth = B.questions(parent, model)
    court = watched[:, :24].copy()
    cases["Breakout"] = np.concatenate([L.lag(model.codes(torch.from_numpy(x)).detach().numpy())
                                       for x in np.split(court, 16)])
    for root, name, digest, w in ((fresh, "letter_keys.npy", C.D.LETTER_KEYS, "E"),
                                  (veto, "breakout_keys.npy", C.COURT_KEYS, "Breakout")):
        require(A.digest(root/name) == digest, "Changed prior open keys")
        np.testing.assert_allclose(cases[w], np.load(root/name), rtol=1.e-10, atol=1.e-10, strict=True)
    R.lookup(record, cases)
    costs, device = trace(folder, source, resume, movie, record)
    writes = record["writes"]
    joined = C.joined_blocks(folder, before, hashes, writes)
    saved = C.snapshots(folder, TICKS, ids, reference, before, opening, writes, joined, event)
    print("Checked every decision, clock and state. Release", event, "ordered", event-JOIN, flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
        count = replay_all(codec, net, base, ids, reference, before, opening, movie, writes, costs, saved,
                           joined, event)
        print("Replayed all", count, "actual AdamW steps through the last forecast", flush=True)
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth["E"] = etruth
    rows, slow, original = score(out, fresh, isolate, model, base, ids, reference, history, court,
                                 targets, saved, record, before, event, truth, workers)
    result = verdict(event, evidence, tally, rows[str(END)], slow)
    arm = dict(rows=rows, permanent=slow, cede=event, access=tally, **evidence, **result,
               rescued=int(record["rescued"].sum()), refusals=int((record["chosen"] == Q.REFUSE).sum()),
               requests=int(record["requests"].sum()), held=int(record["held"].sum()))
    print("Safe, on time, learned and permanent", result, flush=True)
    archive(out/"summary.json", dict(arms=dict(Cede=arm), end=END, device=device, overlap=overlap,
                                     control=original, **result), False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "fresh", "cede", "cal", "smooth", "twice",
                 "isolate", "letter", "veto", "parent"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--arms", nargs="+", choices=("Cede",), required=True)
    audit(**vars(p.parse_args()))
