"""Task 00355. Verify replacement of two moment pairs by a new key and private writer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import bound_check as B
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
import relative_check as R
import synapse_check as Y
import transition_check as T
import twokeys_check as K
import vectors_check as V
import veto_check as Q
import writer_check as W

IDLE = 4
FIELDS = ("sums", "counts", "high", "mapping")
SHA = {
    "frames.npy": "68ebaec3cd3c70e847ab8148442c9eb38ec507a50c0900382b042d214d93320f",
    "clips.npy": "7ffc9cd4d0ac94291accbb8d2f423366797879a8cc42d991f9373ec30d52dce3",
    "loss.npy": "b7468d4f208268ad2d200f29ead0b718de99525e914a25cf948755cc2fe0d41a",
    "stream.npz": "68a4c07dbb6a4a18d7233e818084ace10c49db2c68950b7af2d6970d81d827d4",
    "nearby_keys.npy": "2cc0596f3516abb3e205d9fb3b1ad91a2be8efbb2f28acd671cab587e3329a08",
    "letter_keys.npy": "276462b99456dd8c9a8a9a6615f5701d28f653d136a37e4d718a7e36e257de16",
    "breakout_keys.npy": "98c60206f83ddbebbf9bcf2d1770923933c241b1bf1a6c1a365cdedea6c94fca",
}
CONTROL = "44d547c353f1a316cf3b41e19b1a0465aebc5ad97c44014537370689314b78e9"
COSTS = "93735d5c96d4d72639555ce7b42b0d0fb05938817913fa39bca0340f1fb2921c"


def budget(n, width=15808, centers=4096):
    """Stored arrays in bytes. Exclude shared weights, logs, scratch and common temporary copies."""
    require(n in (3, 4), "Invalid bank size")
    active = 6-n
    keys = n+1
    parts = dict(values=4*width*n, moments=8*width*active, sums=4*keys*centers)
    meta = dict(clocks=8*active, resident=8*active, counts=16*keys, mapping=keys)
    return dict(**parts, **meta, arrays=sum(parts.values()), with_metadata=sum(parts.values())+sum(meta.values()))


def route(keys, flags, old, ticks):
    """Start with a vacant row for the audit and ignore it until the first complete refusal run."""
    n = len(flags)
    s = np.vstack((old["sums"][-1], np.zeros_like(old["sums"][-1, :1])))
    c, h = (np.r_[old[k][-1], np.int64(0)] for k in ("counts", "high"))
    m = np.r_[old["mapping"][-1], np.uint8(Q.REFUSE)]
    snapshots = []
    def save():
        snapshots.append((s.copy(), c.copy(), h.copy(), m.copy()))
    save()
    chosen = np.full(n, Q.REFUSE, np.uint8)
    writes = np.full(n, IDLE, np.uint8)
    requests, held, rescued, split = np.zeros((4, n), bool)
    similarity, threshold = np.empty((2, n), np.float64)
    previous = int(old["chosen"][-1])
    run = int(np.cumprod(old["chosen"][-31:][::-1] == previous).sum())
    parent = -1
    for t, (x, flag) in enumerate(zip(keys, flags, strict=True)):
        j, similarity[t], threshold[t], rescued[t] = R.admit(x, flag, s, c, h, previous)
        if parent == -1 and flag and j == Q.REFUSE:
            requests[t] = True
            if t < 31 or not requests[t-31:t].all():
                held[t] = True
            else:
                require((writes[t-31:t] == IDLE).all(), "Active writer at split")
                candidates = np.flatnonzero((c > 0) & (2*h > c))
                require(len(candidates), "No high-error parent")
                cosine = [np.dot(s[k], x)/np.linalg.norm(s[k]) for k in candidates]
                parent = int(m[candidates[np.argmax(cosine)]])
                require(0 <= parent < 3, "Wrong owner")
                split[t] = True
                m[m == 3] = 4
                j, m[4] = 4, 3
        run = 32 if split[t] else 0 if j == Q.REFUSE else run+1 if j == previous else 1
        previous = chosen[t] = j
        residents = (parent, 3) if parent >= 0 else (0, 1, 2)
        if j != Q.REFUSE and m[j] in residents:
            s[j] += x
            c[j] += 1
            h[j] += flag
            if run >= 32:
                writes[t] = m[j]
        if t+1 in ticks:
            save()
    result = dict(zip(FIELDS, map(np.stack, zip(*snapshots, strict=True)), strict=True))
    return dict(result, ticks=np.asarray(ticks, np.int64), chosen=chosen, writes=writes, requests=requests,
                held=held, cede=np.zeros(n, bool), rescued=rescued, split=split, parent=np.int64(parent),
                similarity=similarity, threshold=threshold)


def lookup(record, keys):
    base = [dict(zip(FIELDS, values, strict=True)) for values in
            zip(*(record[k] for k in FIELDS), strict=True)]
    for w, q in keys.items():
        prev, current = [], []
        for state in base:
            use = state["counts"] > 0
            trimmed = {k: v[use][None] for k, v in state.items()}
            N.lookup(trimmed, q)
            prev.append(trimmed["original_F_route"][0])
            current.append(trimmed["F_route"][0])
        record["original_"+w+"_route"] = np.stack(prev)
        record[w+"_route"] = np.stack(current)


def trace(folder, nearby, relative, source, ticks, movie, record, event):
    expected = dict(arm="Cede", source=source, source_arm="Cede", seed=N.SEED, block=H.BLOCK,
                    saves=list(ticks), resume_sha256=A.digest(relative/"Cede"/"48000.npz"),
                    private=15808, shared=2683392, lr=A.LR)
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"device", "torch", "cuda"}
            and all(info[k] == v for k, v in expected.items()), "Changed trial settings")
    K.selection(folder/"selection.npz", record)
    written = record["writes"]
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Wrong update fields")
        raw = hashlib.sha256(movie[:ticks[-1]+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(raw, np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], written, strict=True)
        costs = f["losses"]
    require(costs.shape == (len(written), 2) and costs.dtype == np.float32 and np.isfinite(costs).all()
            and (costs[written == IDLE] == -1).all() and (costs[written < IDLE] >= 0).all(),
            "Invalid applied or skipped costs")
    control = E.archived(nearby/"Cede"/"selection.npz", CONTROL)
    train = E.archived(nearby/"Cede"/"training.npz", COSTS)
    np.testing.assert_array_equal(record["chosen"][:event-1], control["chosen"][:event-1], strict=True)
    np.testing.assert_array_equal(costs[:event-1], train["losses"][:event-1], strict=True)
    require(control["chosen"][event-1] == Q.REFUSE, "Split did not replace a refusal")
    return costs, info["device"]


def blocks(folder, prior, writes, hashes):
    ledger = H.ledger(np.r_[prior, writes], IDLE)
    mask = ledger["tick"] > len(prior)
    events = ledger["tick"][mask]
    with np.load(folder/"blocks.npz") as f:
        require(set(f) == {"tick", "slot", "sha256"}, "Bad snapshot manifest")
        np.testing.assert_array_equal(f["tick"], events-len(prior), strict=True)
        np.testing.assert_array_equal(f["slot"], ledger["slot"][mask], strict=True)
        digests = f["sha256"]
    require(digests.shape == (len(events), 32) and digests.dtype == np.uint8, "Bad digests")
    return hashes | dict(zip(events.tolist(), digests, strict=True))


def state(path, ids, resident, clocks):
    with np.load(path) as f:
        require(set(f) == {"indices", "values", "moments", "steps", "resident"}, "Unexpected state")
        np.testing.assert_array_equal(f["indices"], ids, strict=True)
        np.testing.assert_array_equal(f["resident"], resident, strict=True)
        np.testing.assert_array_equal(f["steps"], clocks[resident], strict=True)
        values, moments = f["values"], f["moments"]
    require(values.shape == (len(clocks), len(ids)) and moments.shape == (len(resident), 2, len(ids))
            and values.dtype == moments.dtype == np.float32 and np.isfinite(values).all()
            and np.isfinite(moments).all() and (moments[:, 1] >= 0).all(), "Invalid reduced storage")
    return values, moments, clocks[resident]


def row(saved, j, resident):
    i = list(resident).index(j)
    return saved[0][j], saved[1][i], saved[2][i]


def snapshots(folder, ids, ticks, opening, prior, writes, hashes, event, parent):
    """Measure original updates by source tick, including inherited promotions after a switch."""
    joined = np.r_[prior, writes]
    origin = H.ledger(prior, IDLE)
    n = len(prior)
    # No pre-split writer other than the inherited court tail updates here.
    require(not ((writes[:event-1] != IDLE) & (writes[:event-1] != 0)).any() and parent == 1,
            "Different pre-split writer history")
    require(np.isin(writes[event-1:], (parent, 3, IDLE)).all(), "Write to retired optimizer")
    visible, slow, pending = {}, {}, {}
    for t in ticks:
        applied = joined[:n+t]
        ledger = H.ledger(applied, IDLE)
        after = t >= event
        resident = np.array([parent, 3] if after else [0, 1, 2], np.int64)
        stored = opening[1][2]-(np.bincount(prior[origin["status"] == H.STORED], minlength=3))
        if after:
            stored = np.r_[stored, opening[1][2][parent]]
        stored += np.bincount(applied[ledger["status"] == H.STORED], minlength=len(stored))
        live = stored+np.bincount(applied[ledger["status"] == H.LIVE], minlength=len(stored))
        visible[t] = state(folder/f"{t}.npz", ids, resident, live)
        slow[t] = state(folder/f"slow_{t}.npz", ids, resident, stored)
        pending[t] = H.pending_state(folder/f"pending_{t}.npz", len(ids), ledger, stored, hashes)
        for j in range(len(stored)):
            when = ledger["confirmed"][j]
            if j in resident:
                if when is None:
                    T.equal_state(row(slow[t], j, resident), H.row(opening[1], parent if j == 3 else j))
                else:
                    np.testing.assert_array_equal(H.digest(*row(slow[t], j, resident)), hashes[when], strict=True)
            else:
                require(when in (None, origin["pending"], origin["confirmed"][j]),
                        "Unexpected update retained by retired specialist")
                expected = opening[2][0] if when == origin["pending"] else opening[1][0][j]
                np.testing.assert_array_equal(slow[t][0][j], expected, strict=True)
            if j != ledger["active"]:
                np.testing.assert_array_equal(visible[t][0][j], slow[t][0][j], strict=True)
                if j in resident:
                    T.equal_state(row(visible[t], j, resident), row(slow[t], j, resident))
        if ledger["pending"] == n+t:
            T.equal_state(row(visible[t], ledger["active"], resident), pending[t])
    for branch, old in zip((visible, slow, pending), opening, strict=True):
        T.equal_state(branch[0], old)
    return visible, slow, pending


def replay_prefix(codec, net, base, ids, prior, opening, movie, writes, costs, saved, hashes, event, parent):
    """Re-execute the transition including the parent's inherited AdamW moments and clock."""
    visible, slow, pending = saved
    start = len(prior)
    incoming = H.ledger(prior, IDLE)
    trajectory = {incoming["pending"]: opening[2]}
    require(event <= 500, "Recruitment absent from prefix")

    def committed(j, when):
        if when in trajectory:
            return trajectory[when]
        require(when == incoming["confirmed"][j], "Unaccounted block")
        return H.row(opening[1], j if j != 3 else parent)

    joined = np.r_[prior, writes[:1000]]
    for a, b, j in H.spans(writes[:1000], IDLE):
        if not a and j == incoming["active"]:
            point = H.row(opening[0], j)
        else:
            before = H.ledger(joined[:start+a], IDLE)
            point = committed(j, before["confirmed"][j])
        marks = {i-start for i in hashes if start+a < i <= start+b} | {b}
        if a < 500 <= b:
            marks.add(500)
        for stop in sorted(marks):
            v, m, loss = P.replay(codec, net, base, ids, point, movie[a:stop+31].copy(), A.LR)
            np.testing.assert_array_equal(loss, costs[a:stop], strict=True)
            point = trajectory[start+stop] = v, m, np.int64(point[2]+stop-a)
            if start+stop in hashes:
                np.testing.assert_array_equal(H.digest(*point), hashes[start+stop], strict=True)
            a = stop
    ledger = H.ledger(joined[:start+500], IDLE)
    resident = [parent, 3]
    for j, when in enumerate(ledger["confirmed"]):
        expected = committed(j, when)
        if j in resident:
            T.equal_state(row(slow[500], j, resident), expected)
            live = trajectory[start+500] if j == ledger["active"] else expected
            T.equal_state(row(visible[500], j, resident), live)
        else:
            np.testing.assert_array_equal(slow[500][0][j], expected[0], strict=True)
    if ledger["pending"] is not None:
        T.equal_state(pending[500], trajectory[ledger["pending"]])


def coverage(prior, record, t):
    writes, raw = record["writes"][:t], record["chosen"][:t]
    ledger = H.ledger(np.r_[prior, writes], IDLE)
    status = ledger["status"][len(prior):]
    require(((status == H.SKIP) == (writes == IDLE)).all(), "Wrong lifetime counts")
    ii = np.arange(t)

    def count(ix):
        accepted = ix & (raw != Q.REFUSE)
        active = ix & (writes < IDLE)
        stored = ix & (status == H.STORED)
        return dict(total=int(ix.sum()), refused=int((ix & ~accepted).sum()), accepted=int(accepted.sum()),
                    keys=np.bincount(raw[accepted], minlength=5).tolist(),
                    rescued=int(record["rescued"][:t][ix].sum()),
                    writes=np.bincount(writes[active], minlength=IDLE).tolist(),
                    confirmed=np.bincount(writes[stored], minlength=IDLE).tolist(),
                    wrong_write=int((active & (writes != 3)).sum()),
                    wrong_committed=int((stored & (writes != 3)).sum()), **H.counts(status[ix]))

    old = H.ledger(prior, IDLE)["status"] == H.LIVE
    return dict(mixed=count(ii < 31), pure=count(ii >= 31), within_board=count(ii % N.PERIOD >= 31),
                board_change=count((ii >= 31) & (ii % N.PERIOD < 31)),
                inherited_tail=H.counts(ledger["status"][:len(prior)][old]), **H.counts(status))


def readings(folder, nearby, record, prior, saved, views, ticks, truth, copied, event, parent):
    branches = []
    for j, prefix in enumerate(("", "permanent_")):
        rows = {}
        for i, t in enumerate(ticks):
            keys = {w: record[w+"_route"][i] for w in (*U.WORLDS, "F")}
            row = rows[str(t)] = N.scores(views[j, t], keys, truth, copied)
            require(row == json.loads((folder/f"{prefix}score_{t}.json").read_text()),
                    f"Inconsistent {prefix}score at {t}")
            if t <= 6000:
                baseline = json.loads((nearby/"Cede"/f"{prefix}score_{t}.json").read_text())
                if not t:
                    require(row == baseline, "Changed starting scores")
                row["vs_nearby"] = {k: value-baseline["Key"]["pct"][k]
                                    for k, value in row["Key"]["pct"].items()}
            pct = row["Key"]["pct"]
            row["paddle"] = J.rate(row["Key"], "paddle")
            row["ball"] = J.rate(row["Key"], "ball")
            row["failed"] = Y.floors(pct)
            if pct["DF"] < 60:
                row["failed"].append("DF")
            if row["paddle"] < 70:
                row["failed"].append("paddle")
            row.update(coverage(prior, record, t))
            initial = saved[j][0][0]
            residents = [0, 1, 2]
            if t >= event:
                initial = np.vstack([initial, initial[parent]])
                residents = [parent, 3]
            row.update(A.changes(saved[j][t], (initial,)))
            row.update(resident=residents, passed=not row["failed"], d_key=N.movement(record, i))
        branches.append(rows)
    return branches


def audit(out, relative, nearby, vision, discs, letter, parent, cal, workers, replay):
    require(workers > 0, "Invalid CPU pool")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    folder = out/"Cede"
    with np.load(folder/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, U.LENGTH), "Unexpected horizon")
    ticks = tuple(t for t in L.SAVES if t <= end)
    for filename, digest in SHA.items():
        require(A.digest(nearby/filename) == A.digest(out/filename) == digest, "Changed "+filename)
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Wrong probe calibration")
    movie = np.load(out/"frames.npy", mmap_mode="r")
    clips = np.load(out/"clips.npy", mmap_mode="r")
    flags = np.load(out/"loss.npy")[:end].sum(1) > bounds["thresholds"]["Maximum"]
    model = F.initial(vision)
    base, source = V.original(discs, 960000)
    ids = V.expected("Vectors", model.predictor)
    old, prior, hashes, opening = U.inherit(relative, ids)
    prior[prior == 3] = IDLE
    record = route(A.features(clips[:end+28], end), flags, old, ticks)
    require(record["split"].sum() == 1, "Expected one split")
    event, owner = int(record["split"].argmax())+1, int(record["parent"])
    keys = E.archived(parent/"keys.npz", E.KEYS)
    keys = {k: keys[k] for k in ("A", "D", "Discs")}
    for w, path in (("E", "letter"), ("Breakout", "breakout"), ("F", "nearby")):
        keys[w] = np.load(out/f"{path}_keys.npy")
    lookup(record, keys)
    costs, device = trace(folder, nearby, relative, source, ticks, movie, record, event)
    writes = record["writes"]
    joined = blocks(folder, prior, writes, hashes)
    saved = snapshots(folder, ids, ticks, opening, prior, writes, joined, event, owner)
    print("Verified common prefix, split, owner, optimizer storage and promotions", event, owner, flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
        replay_prefix(codec, net, base, ids, prior, opening, movie, writes, costs, saved, joined, event, owner)
        print("Independent first 1000 ticks with split verified", flush=True)
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    history, truth["E"] = L.questions(L.substitution())
    next_history, truth["F"] = N.questions(N.rule())
    court, targets = J.open_cases()
    copied = Q.court_counts(J.detect(court[:, -1].copy(), targets, {}))
    views = N.forecasts(out, relative, saved, base["weights"].numpy()[ids], model, base, ids,
                        history, next_history, court, targets, workers)
    rows, slow = readings(folder, nearby, record, prior, saved, views, ticks, truth, copied, event, owner)
    live, permanent = N.decide(rows), N.decide(slow)
    require(end == 6000 or live["proceed"], "Invalid continuation")
    result = dict(rows=rows, permanent=slow, live_decision=live, permanent_decision=permanent,
                  split=event, parent=owner, requests=int(record["requests"].sum()),
                  held=int(record["held"].sum()), **coverage(prior, record, end), **live)
    storage = dict(before=budget(3), after=budget(4))
    report = dict(arms={"Cede": result}, end=end, device=device, block=H.BLOCK, storage=storage,
                  proceed=live["proceed"], advance=live["advance"])
    archive(out/"summary.json", report, False)
    print("Pure F, active and permanent verdicts", result["pure"], live, permanent, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "relative", "nearby", "vision", "discs", "letter", "parent", "cal"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    audit(**vars(parser.parse_args()))
