"""Task 00343. Reconstruct update lifetimes and independently check buffered AdamW."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import bound_check as B
import competition_check as C
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import packed_check as P
import return_check as R
import synapse_check as Y
import transition_check as T
import vectors_check as V
import veto_check as Q
import writer_check as W

BLOCK = 32
SKIP, STORED, DISCARDED, LIVE = range(4)
MOVIE = "26c5cd18cde5136cf6c6afc1d99be68d2029f1aa11311cf301948f8c29097086"
STREAM = "8b5474973ac986b053061387f029299e7267f4418617bc0c9cd8e0093482c2f7"
SELECT = {"Three": "24e3598c60036b5d684a30334b0c937a8b586bf43862d2c76b9cd1e8e65c4ada",
          "Four": "1d825e3389fcf2a1e6434f19598607f90ecb4f40e8268d1f85cc56573d8d43ce"}
TRACE = {"Three": "97bca5712a273bc62c8cd9206a0f3af21fe6375d13881549b8a4fda43ef748f4",
         "Four": "36de3cca23065e926836b12d2594e573be5d5d7f120caede7dc7fdeec8368701"}


def spans(writes, n):
    if not len(writes):
        return
    require(writes.dtype == np.uint8 and (writes <= n).all(), "Invalid slot or skip")
    edges = np.r_[0, 1+np.flatnonzero(np.diff(writes)), len(writes)]
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        if writes[a] != n:
            yield int(a), int(b), int(writes[a])


def ledger(writes, n):
    """Classify updates by their fate as of the last observed tick, never beyond it."""
    disposition = np.full(len(writes), SKIP, np.uint8)
    active, run, pending = n, 0, None
    times, slots = [], []
    confirmed = [None]*n
    for a, b, j in spans(writes, n):
        length = b-a
        ends = range(a+BLOCK, b+1, BLOCK)
        times.extend(ends)
        slots.extend([j]*len(ends))
        count = max(0, length//BLOCK-1)*BLOCK
        if count:
            confirmed[j] = a+count
        disposition[a:a+count] = STORED
        disposition[a+count:b] = LIVE if b == len(writes) else DISCARDED
        if b == len(writes):
            active, run = j, length
            pending = ends[-1] if ends else None
    return dict(status=disposition, active=active, run=run, confirmed=confirmed, pending=pending,
                tick=np.asarray(times, np.int64), slot=np.asarray(slots, np.uint8))


def digest(value, moments, step):
    h = hashlib.sha256(value.tobytes())
    h.update(moments.tobytes())
    h.update(np.int64(step).tobytes())
    return np.frombuffer(h.digest(), np.uint8)


def blocks(folder, writes, n):
    expected = ledger(writes, n)
    with np.load(folder/"blocks.npz") as f:
        require(set(f) == {"tick", "slot", "sha256"}, "Wrong block ledger fields")
        for k in ("tick", "slot"):
            np.testing.assert_array_equal(f[k], expected[k], strict=True)
        hashes = f["sha256"]
    require(hashes.dtype == np.uint8 and hashes.shape == (len(expected["tick"]), 32),
            "Invalid pending hashes")
    return dict(zip(expected["tick"].tolist(), hashes, strict=True))


def row(state, j):
    return tuple(x[j] for x in state)


def state(path, ids, steps):
    with np.load(path) as f:
        require(set(f) == {"indices", "values", "moments", "steps"}, "Wrong snapshot fields")
        np.testing.assert_array_equal(f["indices"], ids, strict=True)
        np.testing.assert_array_equal(f["steps"], steps, strict=True)
        v, m = f["values"], f["moments"]
    require(v.shape == (len(steps), len(ids)) and m.shape == (len(steps), 2, len(ids))
            and v.dtype == m.dtype == np.float32 and np.isfinite(v).all() and np.isfinite(m).all()
            and (m[:, 1] >= 0).all(), "Wrong state shape or invalid optimizer")
    return v, m, steps


def pending_state(path, width, plan, slow_steps, hashes):
    with np.load(path) as f:
        require(set(f) == {"active", "run", "values", "moments", "step"}, "Wrong pending fields")
        for k in ("active", "run"):
            np.testing.assert_array_equal(f[k], np.int64(plan[k]), strict=True)
        v, m, step = f["values"], f["moments"], f["step"]
    require(v.shape == (width,) and m.shape == (2, width) and v.dtype == m.dtype == np.float32
            and np.isfinite(v).all() and np.isfinite(m).all() and (m[1] >= 0).all()
            and step.shape == () and step.dtype == np.int64, "Invalid pending optimizer")
    when = plan["pending"]
    if when is None:
        require(not v.any() and not m.any() and step == 0, "Uncleared pending snapshot")
    else:
        require(step == slow_steps[plan["active"]]+BLOCK, "Wrong pending step")
        np.testing.assert_array_equal(digest(v, m, step), hashes[when], strict=True)
    return v, m, np.int64(step)


def snapshots(folder, ticks, ids, initial, writes, hashes):
    n = len(initial[2])
    visible, slow, pending = {}, {}, {}
    for t in ticks:
        x = writes[:t]
        plan = ledger(x, n)
        status = plan["status"]
        steps = initial[2]+np.bincount(x[status == STORED], minlength=n)
        current = steps+np.bincount(x[status == LIVE], minlength=n)
        slow[t] = state(folder/f"slow_{t}.npz", ids, steps)
        visible[t] = state(folder/f"{t}.npz", ids, current)
        pending[t] = pending_state(folder/f"pending_{t}.npz", len(ids), plan, steps, hashes)
        for j, when in enumerate(plan["confirmed"]):
            if when is None:
                T.equal_state(row(slow[t], j), row(initial, j))
            else:
                np.testing.assert_array_equal(digest(*row(slow[t], j)), hashes[when], strict=True)
            if j != plan["active"]:
                T.equal_state(row(visible[t], j), row(slow[t], j))
        if plan["pending"] == t:
            T.equal_state(row(visible[t], plan["active"]), pending[t])
    return visible, slow, pending


def replay_prefix(codec, net, base, ids, initial, movie, writes, costs, saved, hashes):
    """Ordinary per-parameter AdamW. Keep a complete trajectory for the first 1,000 ticks."""
    visible, slow, pending = saved
    n = len(initial[2])
    T.equal_state(visible[0], initial)
    T.equal_state(slow[0], initial)
    require(500 in visible and 1000 in visible, "Missing replay checkpoint")
    trajectory = {}
    for a, b, j in spans(writes[:1000], n):
        # The latest confirmed state at the start of this run is independent of its prior tail.
        prior = ledger(writes[:a], n)["confirmed"][j]
        start = row(initial, j) if prior is None else trajectory[prior]
        ends = sorted(set(range(a+BLOCK, b+1, BLOCK)) | {b} | {k for k in (500, 1000) if a < k <= b})
        lo = a
        for hi in ends:
            v, m, loss = P.replay(codec, net, base, ids, start, movie[lo:hi+31].copy(), A.LR)
            np.testing.assert_array_equal(loss, costs[lo:hi], strict=True)
            start = trajectory[hi] = v, m, np.int64(start[2]+hi-lo)
            if hi in hashes:
                np.testing.assert_array_equal(digest(*start), hashes[hi], strict=True)
            lo = hi
    for t in (500, 1000):
        p = ledger(writes[:t], n)
        for j, when in enumerate(p["confirmed"]):
            expected = row(initial, j) if when is None else trajectory[when]
            T.equal_state(row(slow[t], j), expected)
            T.equal_state(row(visible[t], j), trajectory[t] if j == p["active"] else expected)
        if p["pending"] is not None:
            T.equal_state(pending[t], trajectory[p["pending"]])


def trace(folder, previous, opening, arm, source, ticks, movie, prefix, n):
    expected = dict(arm=arm, source=source, source_arm=opening.name, seed=342, block=BLOCK,
                    saves=list(ticks), resume_sha256=A.digest(opening/"48000.npz"),
                    private=15808, shared=2683392, lr=A.LR)
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"device", "torch", "cuda"}
            and all(info[k] == v for k, v in expected.items()), "Different buffer settings")
    require(A.digest(previous/"selection.npz") == A.digest(folder/"selection.npz"), "Changed routes")
    plan = E.archived(folder/"selection.npz", SELECT[arm])
    ref = E.archived(previous/"training.npz", TRACE[arm])
    writes = Q.writes(prefix, plan["chosen"][:ticks[-1]], n)
    np.testing.assert_array_equal(writes, ref["chosen"][:len(writes)], strict=True)
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Wrong update fields")
        raw = hashlib.sha256(movie[:len(writes)+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(raw, np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], writes, strict=True)
        costs = f["losses"]
    require(costs.shape == (len(writes), 2) and costs.dtype == np.float32 and np.isfinite(costs).all()
            and (costs[writes == n] == -1).all() and (costs[writes < n] >= 0).all(), "Bad loss trace")
    seen = set()
    for a, b, j in spans(writes, n):
        if j not in seen:
            # Before any rollback this writer follows the unbuffered trajectory exactly.
            np.testing.assert_array_equal(costs[a:b], ref["losses"][a:b], strict=True)
            seen.add(j)
    return plan, writes, costs, info["device"]


def paired(visible, slow, writes, costs, hashes):
    for readings in (visible, slow):
        R.equivalent(readings, writes, costs)
    for j, k in ((1, 1), (0, 3)):
        first = {t for t in hashes["Three"] if writes["Three"][t-1] == j}
        second = {t for t in hashes["Four"] if writes["Four"][t-1] == k}
        require(first == second, "Different high-error block sequences")
        for t in first:
            np.testing.assert_array_equal(hashes["Three"][t], hashes["Four"][t], strict=True)


def counts(status):
    return {name: int((status == code).sum())
            for name, code in (("committed", STORED), ("discarded", DISCARDED), ("live", LIVE))}


def summarize(rows, visible, selector, writes, labels, ticks):
    n = len(visible[0][2])
    end = ticks[-1]
    # The copied router archive spans all 48k even for a shorter screen.
    selected = dict(selector, chosen=selector["chosen"][:end])
    result = R.summarize(rows, visible, selected, writes, labels, ticks)
    for t in ticks:
        record = ledger(writes[:t], n)
        status = record["status"]
        rows[str(t)].update(counts(status), active=record["active"], run=record["run"],
                            blocks=len(record["tick"]))
    windows = np.lib.stride_tricks.sliding_window_view(np.r_[np.full(31, 3, np.uint8), labels[:end]], 32)
    pure = (windows == windows[:, :1]).all(1)
    for i, w in enumerate((*R.WORLDS, "mixed")):
        idx = pure & (labels[:end] == i) if w != "mixed" else ~pure
        part = result["coverage"][w]
        detail = counts(status[idx])
        require(sum(detail.values()) == part["updates"], "Unaccounted update")
        part.update(detail)
    result.update(counts(status), blocks=len(record["tick"]))
    result["proceed"] = min(rows["6000"]["Key"]["pct"][k] for k in ("D", "E")) >= 80
    return result


def decision(results, end):
    proceed = any(results[a]["proceed"] for a in R.ARMS)
    require(end == 6000 or (end == 48000 and proceed), "Failed paired screen")
    return dict(arms=results, end=end, proceed=proceed, advance=any(results[a]["sustained"] for a in R.ARMS))


def audit(out, previous, three, four, letter, vision, discs, workers, replay, arms):
    require(workers > 0 and sorted(arms) == sorted(R.ARMS), "Expected both buffer arms")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with np.load(out/arms[0]/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, 48000), "Invalid horizon")
    ticks = tuple(t for t in R.SAVES if t <= end)
    for name in ("policy.json", "letter_keys.npy"):
        require(A.digest(previous/name) == A.digest(out/name), f"Changed {name}")
    choice = R.policy(out, three)
    folders = dict(Three=three/choice["source_arm"], Four=four/"Spare")
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    initial, old = R.resume(folders, ids)
    movie = Q.arrays(previous, {"frames": MOVIE})["frames"]
    labels = E.archived(previous/"stream.npz", STREAM)["labels"]
    np.testing.assert_array_equal(movie[:31], Q.arrays(letter, {"frames": Y.MOVIE})["frames"][-31:],
                                  strict=True)
    histories, etruth = C.questions(C.substitution())
    if replay:
        codec, net = V.initial(vision, "cuda")
    visible, slow, records, writes, costs, devices, hashes = {}, {}, {}, {}, {}, {}, {}
    for arm in arms:
        n = len(initial[arm][2])
        folder = out/arm
        records[arm], writes[arm], costs[arm], devices[arm] = trace(
            folder, previous/arm, folders[arm], arm, source, ticks, movie, old[arm]["chosen"], n)
        hashes[arm] = blocks(folder, writes[arm], n)
        saved = snapshots(folder, ticks, ids, initial[arm], writes[arm], hashes[arm])
        visible[arm], slow[arm], _ = saved
        print(arm, "Verified parent trajectory, update lifetimes, stored and pending clocks", flush=True)
        if replay:
            replay_prefix(codec, net, base, ids, initial[arm], movie, writes[arm], costs[arm],
                          saved, hashes[arm])
            print(arm, "Independent replay matched through 1000 including block digests", flush=True)
    require(len(set(devices.values())) == 1, "Expected identical device type")
    paired(visible, slow, writes, costs, hashes)
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth["E"] = etruth
    decoded = R.predictions(out, folders, model, base, ids, visible, ticks, histories, workers)
    results = {}
    for arm in arms:
        rows = B.readings(out/arm, ticks, visible[arm], records[arm], decoded, truth)
        require(rows["0"] == json.loads((folders[arm]/"score_48000.json").read_text()),
                "Changed opening scores")
        results[arm] = summarize(rows, visible[arm], records[arm], writes[arm], labels, ticks)
        print(arm, "Late failures and coverage", results[arm]["failed"], results[arm]["coverage"], flush=True)
    result = decision(results, end)
    result.update(device=devices[arms[0]], policy=choice, block=BLOCK)
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "previous", "three", "four", "letter", "vision", "discs"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--arms", nargs="+", choices=R.ARMS, required=True)
    audit(**vars(p.parse_args()))
