"""Task 00366. Audit one stream across recruitment, guarded updates and cold reactivation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import buffer_check as H
import circuit_check as U
import cohere_check as C
import competition_check as L
import decoy_check as B
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import fourth_check as J
import nearby_check as N
import packed_check as P
import relative_check as X
import repack_check as D
import resident_check as R
import shuffles_check as S
import synapse_check as Y
import temper_check as M
import transition_check as T
import twokeys_check as K
import unbroken_check as Z
import uneven_check as I
import vectors_check as V
import veto_check as Q
import writer_check as W

JOIN, LENGTH, PAD, IDLE = 4596, 52596, 12, 4
TICKS = (0, 500, 3000, 4096, JOIN, 6000, 12000, *range(24000, 52001, 4000), LENGTH)
WORLDS = (*R.WORLDS, "Shuffles")
SOURCE = {
    "frames": ("54fc625a3c4fa7d13b0988fda8b8684cae569c1eedb54d043c046f554b6f41d3",
               "d2f95b21be524681511193aa5a6455ecc685b5cb6323e5d08b52221b4ca0b05a"),
    "clips": ("1946cb524f536558d62917e4bf4932f612ae248153de337ace3f885b04ac5866",
              "aef240c0b11dee9bd168172c3bf3c4a51cdc59faf23851a852818238ac8df3ce"),
    "loss": ("b0a510afae152d526661075d62c703f26d3372367eecd936f9ee333e0f1e89f6",
             "a33f1e8c32e8a2b2511f1144ce4cd81413961afd520240295ed436016f62d960"),
}


@torch.inference_mode()
def recording(out, shuffles, uneven, model):
    """Check both unaltered stretches, then recompute all affected and padded batches."""
    require(A.digest(uneven/"stream.npz") == "804bb4f24f01523e931461c95898380333a046448d28ce0be696748039fc814a",
            "Uneven visits changed")
    order, lengths, labels = I.timeline()
    with np.load(uneven/"stream.npz") as f:
        success = np.r_[np.zeros(JOIN, bool), f["success"]]
    y = np.r_[np.full(4096, 6, np.uint8), np.full(500, 5, np.uint8), labels]
    fields = dict(length=np.int64(LENGTH), join=np.int64(JOIN), padding=np.int64(PAD),
                  order=np.r_[np.array([6, 5], np.uint8), order], labels=y, success=success,
                  lengths=np.r_[4096, 500, lengths])
    with np.load(out/"stream.npz") as f:
        require(set(f) == set(fields), "Wrong measurement fields")
        for k, a in fields.items():
            np.testing.assert_array_equal(f[k], a, strict=True)
    data = []
    for k, expected in SOURCE.items():
        paths = [root/(k+".npy") for root in (shuffles, uneven)]
        require(tuple(map(A.digest, paths)) == expected, "Different reference "+k)
        a, b, x = (np.load(p, mmap_mode="r") for p in (*paths, out/(k+".npy")))
        require(x.shape == (JOIN+len(b)+PAD, *b.shape[1:]) and x.dtype == b.dtype, "Wrong shape")
        # Tail of first tape includes the old 31-frame context. No old context of the
        # second tape survives. Encoded and loss starts in the affected seam shift by 31.
        n = JOIN+dict(frames=31, clips=28, loss=0)[k]
        np.testing.assert_array_equal(a[:n], x[:n], strict=True)
        np.testing.assert_array_equal(b[31:], x[JOIN+31:-PAD], strict=True)
        data.append(x)
    movie, clips, loss = data
    np.testing.assert_array_equal(movie[-PAD:], np.repeat(movie[-PAD-1:-PAD], PAD, axis=0))
    for i in {j//384*384 for j in (JOIN, JOIN+31, len(clips)-1)}:
        idx = np.arange(i, min(i+384, len(clips)))[:, None]+np.arange(4)
        z = model.codes(torch.from_numpy(movie[idx]))[:, 0].numpy()
        np.testing.assert_array_equal(z, clips[i:i+len(idx)], strict=True)
    for i in {j//64*64 for j in (JOIN, JOIN+31, LENGTH)}:
        Z.probe_batch(model, movie[i:i+95], clips[i:i+92], loss[i:i+64], np.empty((64, 4096)), 0)
    return movie[:-PAD], clips[:-PAD], loss[:-PAD], y


def sum32(xs, width):
    total = np.zeros(width, np.float32)
    for x in xs:
        total += x
    return total


def route(features, flags, old, ticks):
    """Audit by reducing the exact source rows in each block, without swapping buffers."""
    n = len(flags)
    s = np.vstack([old["sums"][-1], np.zeros_like(old["sums"][-1, :1])])
    width = s.shape[1]
    c, h = (np.r_[old[k][-1], np.int64(0)] for k in ("counts", "high"))
    m = np.r_[old["mapping"][-1], np.uint8(Q.REFUSE)]
    history = np.r_[old["chosen"][-31:], np.full(n, Q.REFUSE, np.uint8)]
    writes = np.full(n, IDLE, np.uint8)
    requests, rescued, split, rejected, added, promoted = np.zeros((6, n), bool)
    agreement, required, similarity, threshold = np.full((4, n), -1.)
    owner = -1
    event = None
    block, tests, age, current, previous = [], [], 0, [], []

    def snapshot():
        return dict(sums=s.copy(), counts=c.copy(), high=h.copy(), mapping=m.copy(),
                    age=age, flags=sum(int(v) for _, v in current),
                    pending_flags=sum(int(v) for _, v in previous),
                    work=sum32((x for x, _ in current), width),
                    pending=sum32((x for x, _ in previous), width),
                    waiting=len(block), agreement_sum=sum32(block, width))

    saved = [snapshot()]
    for i, (x, flag) in enumerate(zip(features, flags, strict=True)):
        j, similarity[i], threshold[i], rescued[i] = X.admit(x, flag, s, c, h, history[i+30])
        requests[i] = owner < 0 and flag and j == Q.REFUSE
        if requests[i]:
            block.append(x.copy())
            if len(block) == 32:
                k, a, b = C.test_block(block, s, c, h)
                agreement[i], required[i], rejected[i] = a, b, a < b
                tests.append(dict(first=i-30, last=i+1, parent=int(m[k]), agreement=a, required=b,
                                  rejected=bool(rejected[i])))
                block.clear()
                if not rejected[i]:
                    owner, event, split[i] = int(m[k]), i, True
                    require(owner < 3 and (writes[i-31:i] == IDLE).all(), "Invalid split")
                    m[m == 3] = 4
                    j, m[4] = 4, 3
        else:
            block.clear()
        history[i+31] = j
        if j != Q.REFUSE and m[j] < (3 if event is None else 4):
            start = i if event is None else max(i, event+31)
            if (history[start:i+32] == j).all():
                writes[i] = m[j]
            if event is None or i == event:
                s[j] += x
                c[j] += 1
                h[j] += flag
                added[i] = True
        if event is not None:
            if writes[i] != writes[i-1]:
                current, previous, age = [], [], 0
            if writes[i] < IDLE:
                age += 1
                if i != event:
                    current.append((x.copy(), flag))
                if age % 32 == 0:
                    if previous:
                        s[j] += sum32((z for z, _ in previous), width)
                        h[j] += sum(int(v) for _, v in previous)
                        c[j] += len(previous)
                        promoted[i] = True
                        added[i-63:i-31] = True
                    previous, current = current, []
        if i+1 in ticks:
            saved.append(snapshot())
    fields = {k: np.stack([snap[k] for snap in saved]) for k in saved[0]}
    record = dict(**fields, ticks=np.asarray(ticks, np.int64), chosen=history[31:], writes=writes,
                  similarity=similarity, threshold=threshold, rescued=rescued, split=split,
                  parent=np.int64(owner), cede=np.zeros(n, bool), requests=requests, promoted=promoted,
                  held=requests & ~split, agreement=agreement, required=required, rejected=rejected,
                  incorporated=added)
    return record, tests


def decisions(folder, shuffles, nearby, parent, cal, discs, old, clips, loss, ticks):
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Different calibration")
    flags = loss[:ticks[-1]].sum(1) > bounds["thresholds"]["Maximum"]
    record, tests = route(A.features(clips[:len(flags)+28], len(flags)), flags, old, ticks)
    raw = E.archived(parent/"keys.npz", E.KEYS)
    queries = {w: raw[w] for w in ("A", "D", "Discs")}
    for w, stem in (("F", "nearby"), ("E", "letter"), ("Breakout", "breakout")):
        name = stem+"_keys.npy"
        require(A.digest(folder.parent/name) == A.digest(nearby/name) == D.SHA[name], "Different open keys")
        queries[w] = np.load(folder.parent/name)
    D.lookup(record, queries)
    K.selection(folder/"selection.npz", record)
    report = S.details(record, tests, 4096)
    event = report["split"]
    require(event is not None, "Missing prior allocation")
    with np.load(shuffles/"Agreement"/"selection.npz") as f:
        for k in ("split", "rejected", "agreement", "required", "chosen", "writes"):
            np.testing.assert_array_equal(record[k][:event], f[k][:event], strict=True)
        for k in ("chosen", "writes"):
            diff = np.flatnonzero(record[k][:JOIN] != f[k][:JOIN])
            report["first_"+k+"_difference"] = int(diff[0])+1 if len(diff) else None
    return record, report


def trace(folder, relative, source, movie, record, shuffles, report):
    w = record["writes"]
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm="Journey", source=source, source_arm="Cede", seed=365, visits=364,
                    saves=record["ticks"].tolist(), resume_sha256=A.digest(relative/"Cede"/"48000.npz"),
                    block=32, private=15808, shared=2683392, lr=A.LR, cold_lr=M.COLD)
    require(set(info) == set(expected) | {"device", "torch", "cuda"}
            and all(info[k] == v for k, v in expected.items()), "Incorrect settings")
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Wrong training fields")
        raw = np.frombuffer(hashlib.sha256(movie[:31+len(w)]).digest(), np.uint8)
        np.testing.assert_array_equal(f["sha256"], raw, strict=True)
        np.testing.assert_array_equal(f["chosen"], w, strict=True)
        cost = f["losses"]
    require(cost.shape == (len(w), 2) and cost.dtype == np.float32 and np.isfinite(cost).all()
            and (cost[w == IDLE] == -1).all() and (cost[w < IDLE] >= 0).all(), "Bad loss trace")
    with np.load(shuffles/"Agreement"/"training.npz") as f:
        ii = np.flatnonzero((cost[:JOIN] != f["losses"][:JOIN]).any(axis=1))
        report["first_loss_difference"] = int(ii[0])+1 if len(ii) else None
        require(not len(ii) or ii[0]+1 > report["split"], "Different pre-split loss")
    return cost, info["device"]


def timeline(prior, opening, w, ticks, event, owner):
    """Derive all three opening clocks before handing off to the two-history audit."""
    n, split = len(prior), event-1
    joint = np.r_[prior, w[:split]]
    old = H.ledger(prior, IDLE)
    inherited = opening[1][2]-np.bincount(prior[old["status"] == H.STORED], minlength=3)
    points = {}
    for t in sorted({t for t in ticks if t < event} | {split}):
        y = joint[:n+t]
        plan = H.ledger(y, IDLE)
        slow = inherited+np.bincount(y[plan["status"] == H.STORED], minlength=3)
        live = slow+np.bincount(y[plan["status"] == H.LIVE], minlength=3)
        points[t] = dict(active=plan["active"], run=plan["run"], slow=slow, live=live,
                         resident=np.arange(3), visible=np.arange(3))
    require(points[split]["active"] == IDLE and w[split] == 3, "Busy writer at allocation")
    post, view = R.timeline(w[split:], [t-split for t in ticks if t >= event], IDLE, 0,
                            [owner, 3], np.repeat(points[split]["slow"][owner], 2), 0)
    points.update({split+t: row for t, row in view.items() if t})
    residents = np.full((len(w), 3), IDLE, np.uint8)
    residents[:split] = [0, 1, 2]
    residents[split:, :2] = post["residents"]
    logs = dict(cold=np.r_[np.zeros(split, bool), post["cold"]],
                evicted=np.r_[np.full(split, IDLE, np.uint8), post["evicted"]], residents=residents)
    return points, logs


def events(folder, prior, opening, hashes, w, ticks, event, owner):
    points, logs = timeline(prior, opening, w, ticks, event, owner)
    with np.load(folder/"events.npz") as f:
        require(set(f) == set(logs), "Wrong event fields")
        for k, x in logs.items():
            np.testing.assert_array_equal(f[k], x, strict=True)
    rates = M.rates(w, logs["cold"])
    np.testing.assert_array_equal(np.load(folder/"cold_rate.npy"), rates, strict=True)
    plan = H.ledger(np.r_[prior, w], IDLE)
    mask = plan["tick"] > len(prior)
    emitted = plan["tick"][mask]
    with np.load(folder/"blocks.npz") as f:
        require(set(f) == {"tick", "slot", "sha256", "values_sha256"}, "Wrong block fields")
        np.testing.assert_array_equal(f["tick"], emitted-len(prior), strict=True)
        np.testing.assert_array_equal(f["slot"], plan["slot"][mask], strict=True)
        for k in ("sha256", "values_sha256"):
            require(f[k].shape == (len(emitted), 32) and f[k].dtype == np.uint8, "Bad block hashes")
        joined = hashes | dict(zip(emitted.tolist(), f["sha256"], strict=True))
        values = dict(zip(emitted.tolist(), f["values_sha256"], strict=True))
    return points, dict(**logs, rates=rates), joined, values


def snapshots(folder, ids, prior, opening, writes, ticks, points, hashes, values, event, owner):
    joined = np.r_[prior, writes]
    origin = H.ledger(prior, IDLE)
    source = H.ledger(joined[:len(prior)+event-1], IDLE)["confirmed"][owner]
    visible, slow, pending = {}, {}, {}
    for t in ticks:
        plan = H.ledger(joined[:len(prior)+t], IDLE)
        info = points[t]
        require(info["active"] == plan["active"] and info["run"] == plan["run"], "Wrong run duration")
        owners, shown = info["resident"], info["visible"]
        slow[t] = D.state(folder/f"slow_{t}.npz", ids, owners, info["slow"])
        visible[t] = D.state(folder/f"{t}.npz", ids, shown, info["live"])
        pending[t] = H.pending_state(folder/f"pending_{t}.npz", len(ids), plan, info["slow"], hashes)
        for j in range(len(info["slow"])):
            when, original = plan["confirmed"][j], j
            if j == 3 and when is None:
                when, original = source, owner
            if when in values:
                R.verify_value(slow[t][0][j], values[when])
            elif when == origin["pending"]:
                np.testing.assert_array_equal(slow[t][0][j], opening[2][0], strict=True)
            else:
                require(when == origin["confirmed"][original], "Unknown confirmation")
                np.testing.assert_array_equal(slow[t][0][j], opening[1][0][original], strict=True)
            if j in owners:
                state = D.row(slow[t], j, owners)
                if when is None:
                    T.equal_state(state, H.row(opening[1], original))
                else:
                    np.testing.assert_array_equal(H.digest(*state), hashes[when], strict=True)
            if j != plan["active"]:
                np.testing.assert_array_equal(visible[t][0][j], slow[t][0][j], strict=True)
                if j in shown:
                    T.equal_state(D.row(visible[t], j, shown), D.row(slow[t], j, owners))
        if plan["pending"] == len(prior)+t:
            T.equal_state(D.row(visible[t], plan["active"], shown), pending[t])
    for branch, initial in zip((visible, slow, pending), opening, strict=True):
        T.equal_state(branch[0], initial)
    return visible, slow, pending


def replay_prefix(codec, net, base, ids, prior, opening, movie, w, costs, saved, hashes, values,
                  logs, points, event, owner):
    """Replay arrival, cold restart and warm return using ordinary full tensor AdamW."""
    w = w[:6000]
    n = len(prior)
    joined = np.r_[prior, w]
    origin = H.ledger(prior, IDLE)
    source = H.ledger(joined[:n+event-1], IDLE)["confirmed"][owner]
    trajectory = {origin["pending"]: opening[2]}

    def committed(j, when):
        if j == 3 and when is None:
            when, j = source, owner
        if when in trajectory:
            return trajectory[when]
        require(when == origin["confirmed"][j], "Unexpected confirmation")
        return H.row(opening[1], j)

    cold, warm = set(), set()
    for a, b, j in H.spans(w, IDLE):
        if not a and j == origin["active"]:
            point = H.row(opening[0], j)
        else:
            point = committed(j, H.ledger(joined[:n+a], IDLE)["confirmed"][j])
            if logs["cold"][a]:
                cold.add(j)
                point = point[0], np.zeros_like(point[1]), np.int64(0)
            elif j in cold:
                warm.add(j)
        lr = M.COLD if logs["rates"][a] else A.LR
        marks = {t-n for t in values if n+a < t <= n+b} | {b}
        marks.update(t for t in TICKS if a < t <= b)
        for hi in sorted(marks):
            v, m, loss = P.replay(codec, net, base, ids, point, movie[a:hi+31].copy(), lr)
            np.testing.assert_array_equal(loss, costs[a:hi], strict=True)
            point = trajectory[n+hi] = v, m, np.int64(point[2]+hi-a)
            if n+hi in hashes:
                np.testing.assert_array_equal(H.digest(*point), hashes[n+hi], strict=True)
                R.verify_value(v, values[n+hi])
            a = hi
    require(warm, "Did not replay a cold writer on its warm return")
    for t in TICKS:
        if not 0 < t <= len(w):
            continue
        plan = H.ledger(joined[:n+t], IDLE)
        for k, name in enumerate(("visible", "resident")):
            owners = points[t][name]
            for j in range(len(saved[k][t][0])):
                state = (trajectory[n+t] if not k and plan["active"] == j else committed(j, plan["confirmed"][j]))
                np.testing.assert_array_equal(saved[k][t][0][j], state[0], strict=True)
                if j in owners:
                    T.equal_state(D.row(saved[k][t], j, owners), state)
        if plan["pending"] is not None:
            T.equal_state(saved[2][t], trajectory[plan["pending"]])


def coverage(prior, record, labels, logs, event, end):
    """Attribute a promotion to its original source windows, including across the join."""
    w = record["writes"][:end]
    raw = record["chosen"][:end]
    t = np.arange(end)
    y = labels[:end]
    frames = np.r_[np.full(31, 4), y]
    pure = (np.lib.stride_tricks.sliding_window_view(frames, 32) == y[:, None]).all(1)
    plan = H.ledger(np.r_[prior, w], IDLE)
    status = plan["status"][len(prior):]
    kept = status == H.STORED
    before = t < event-1
    wrote = w != IDLE
    wrong = wrote & (w != np.r_[R.SLOT, IDLE][y])
    valid_key = raw != Q.REFUSE
    alien = valid_key & (raw != np.r_[R.KEY, -1][y])
    # Use only confirmations known at this checkpoint. The log's attribution at a
    # tick may include a confirmation that occurs after the checkpoint.
    added = np.where(before, valid_key & (raw > 0), kept | (t == event-1))
    if end == len(record["writes"]):
        np.testing.assert_array_equal(record["incorporated"], added, strict=True)
    interrupted, pending = I.activations(w, {k: a[:end] for k, a in logs.items()})

    def counts(ix):
        def count(mask):
            return int((ix & mask).sum())
        return dict(total=int(ix.sum()), refused=count(~valid_key), accepted=count(valid_key),
                    wrong_key=count(alien), added=count(added), wrong_added=count(added & alien),
                    writes=count(wrote), wrong_write=count(wrong), wrong_committed=count(wrong & kept),
                    correct_committed=count(~wrong & kept), cold=count(logs["cold"][:end]),
                    failed_cold=count(interrupted), pending_cold=count(pending),
                    reduced=count(logs["rates"][:end]), evictions=count(logs["evicted"][:end] < 4),
                    **H.counts(status[ix]))

    at = {w: counts(pure & (y == i)) for i, w in enumerate(WORLDS)}
    edges = np.r_[0, np.flatnonzero(np.diff(y))+1, end]
    visits = []
    for i, j in zip(edges[:-1], edges[1:], strict=True):
        sel = (t >= i) & (t < j)
        visits.append(dict(start=int(i+1), end=int(j), world=WORLDS[y[i]],
                           source=WORLDS[y[i-1]] if i else "Breakout",
                           mixed=counts(sel & ~pure), pure=counts(sel & pure)))
    old = H.ledger(prior, IDLE)["status"] == H.LIVE
    safe = not (kept & (wrong | ~pure)).any()
    guarded = not (~before & added & (alien | ~pure)).any()
    access = all(at[k]["correct_committed"] for k in ("Breakout", "D", "E", "F"))
    by_slot = lambda ix: np.bincount(w[ix & wrote], minlength=4).tolist()
    return dict(coverage=at, visits=visits, mixed=counts(~pure), pure=counts(pure),
                before=counts(before), mixed_before=counts(~pure & before), mixed_after=counts(~pure & ~before),
                first_f=counts((t >= S.PREFIX) & (t < JOIN)), after=counts(~before),
                incorporated=np.bincount(raw[added], minlength=5).tolist(),
                inherited_tail=H.counts(plan["status"][:len(prior)][old]),
                confirmed=by_slot(kept), writes=by_slot(wrote), cold=by_slot(logs["cold"][:end]),
                evictions=int((logs["evicted"][:end] < IDLE).sum()), reduced=by_slot(logs["rates"][:end]),
                safe=safe, guarded=guarded, access=access, **H.counts(status))


def drift(record, i, seed):
    movement = []
    for j, current in enumerate(record["sums"][i]):
        original = record["sums"][0, j] if j < 4 else seed
        if not record["counts"][i, j]:
            movement.append(None)
            continue
        x, y = (a.astype(float) for a in (original, current))
        x /= np.linalg.norm(x)
        y /= np.linalg.norm(y)
        movement.append(dict(cosine=float(x @ y), l2=float(np.linalg.norm(x-y)),
                             added=int(record["counts"][i, j]-record["counts"][0, j])))
    return movement


def decision(live, slow, screen, result, early):
    proceed = not early and screen["safe"] and live["6000"]["screen"]
    late = [t for t in TICKS if t >= 24000]
    failed = [t for t in late if str(t) in live and not live[str(t)]["passed"]]
    lost = [t for t in late if str(t) in slow and not slow[str(t)]["passed"]]
    complete = all(str(t) in live and str(t) in slow for t in late)
    passed = complete and proceed and not (failed or lost)
    return dict(proceed=proceed, failed=failed, permanent_failed=lost, full=complete,
                accuracy=complete and not failed, permanent_accuracy=complete and not lost,
                advance=passed and result["safe"] and result["access"] and result["guarded"])


def readings(folder, shuffles, prior, record, labels, logs, points, saved, views, truth, copied,
             report, ticks, seed):
    live, slow = {}, {}
    event, owner = report["split"], report["parent"]
    w = record["writes"]
    matched = {}
    for i, t in enumerate(ticks):
        keys = {world: record[world+"_route"][i] for world in R.WORLDS}
        ledger = H.ledger(np.r_[prior, w[:t]], IDLE)
        for k, (prefix, branch) in enumerate((("", live), ("permanent_", slow))):
            row = branch[str(t)] = N.scores(views[k, t], keys, truth, copied)
            require(row == json.loads((folder/f"{prefix}score_{t}.json").read_text()), f"Wrong {prefix}score {t}")
            if t in (0, 500, 3000, 4096, JOIN):
                prev = json.loads((shuffles/"Agreement"/f"{prefix}score_{t}.json").read_text())
                if t < event:
                    require(row == prev, "Changed earlier predictions")
                if t == JOIN:
                    matched["permanent" if k else "live"] = dict(previous=prev["Key"]["pct"]["DF"],
                        current=row["Key"]["pct"]["DF"], same=row == prev,
                        gain=row["Key"]["pct"]["DF"]-prev["Key"]["pct"]["DF"])
            reference = saved[k][0][0]
            if t >= event:
                row["ForcedF"] = B.paired(views[k, t], keys, truth, copied)
                reference = np.vstack((reference, saved[1][0][0][owner]))
            R.grade(row)
            row.update(A.changes(saved[k][t], (reference,)))
            row.update(H.counts(ledger["status"][len(prior):]),
                       resident=points[t]["resident" if k else "visible"].tolist(),
                       active=ledger["active"], run=ledger["run"], key_drift=drift(record, i, seed),
                       cold=int(logs["cold"][:t].sum()), evictions=int((logs["evicted"][:t] < IDLE).sum()),
                       writes=np.bincount(w[:t], minlength=5).tolist())
        if t:
            exposure = coverage(prior, record, labels, logs, event, t)
            np.testing.assert_array_equal(exposure["incorporated"], record["counts"][i]-record["counts"][0])
            if t == 6000:
                screen = exposure
    verdict = decision(live, slow, screen, exposure, report["false_allocation"])
    require(not verdict["full"] or verdict["proceed"], "Extended after a failed short screen")
    return dict(**report, **exposure, **verdict, rows=live, permanent=slow, matched=matched)


def audit(out, relative, nearby, shuffles, uneven, vision, discs, letter, parent, cal, workers, replay):
    require(workers > 0, "No workers")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    folder = out/"Journey"
    with np.load(folder/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, LENGTH), "Wrong horizon")
    ticks = tuple(t for t in TICKS if t <= end)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    old, prior, hashes, opening = U.inherit(relative, ids)
    prior[prior == 3] = IDLE
    movie, clips, loss, labels = recording(out, shuffles, uneven, model)
    watched, targets = U.court_questions()
    overlap = U.duplicates(movie, R.questions(watched))
    require(not any(overlap.values()), "Repeated open query")
    print("Verified all inputs, join and open-history overlap", flush=True)
    record, report = decisions(folder, shuffles, nearby, parent, cal, discs, old, clips, loss, ticks)
    event, owner = report["split"], report["parent"]
    seed = next(A.features(clips[event-1:event+28], 1)).astype(np.float32)
    w = record["writes"]
    costs, device = trace(folder, relative, source, movie, record, shuffles, report)
    points, logs, joined, values = events(folder, prior, opening, hashes, w, ticks, event, owner)
    saved = snapshots(folder, ids, prior, opening, w, ticks, points, joined, values, event, owner)
    print("Verified every route, key guard, rate and clock. Recruitment", event, flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
        replay_prefix(codec, net, base, ids, prior, opening, movie, w, costs, saved, joined, values,
                      logs, points, event, owner)
        print("Independent AdamW replay through 6000, cold and warm", flush=True)
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    truth = {k: y[0].reshape(896, 16) for k, y in W.targets().items()}
    history, truth["E"] = L.questions(L.substitution())
    upcoming, truth["F"] = N.questions(N.rule())
    court = watched[:, :24].copy()
    copied = Q.court_counts(J.detect(court[:, -1].copy(), targets, {}))
    views = N.forecasts(out, shuffles, saved, base["weights"].numpy()[ids], model, base, ids,
                        history, upcoming, court, targets, workers)
    result = readings(folder, shuffles, prior, record, labels, logs, points, saved, views, truth, copied,
                      report, ticks, seed)
    before, after = D.budget(3), D.budget(4)
    storage = dict(before=before, after=after, temporary_agreement=16384, guarded_sums=32768,
                   guarded_arrays=after["arrays"]+32768)
    require(storage["guarded_arrays"] <= before["arrays"] == 634624, "Exceeded persistent array limit")
    print("Matched F exposure", result["matched"], "Final decision", result["advance"], flush=True)
    archive(out/"summary.json", dict(arms=dict(Journey=result), overlap=overlap, device=device,
                                     end=end, block=32, storage=storage, advance=result["advance"]), False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "relative", "nearby", "shuffles", "uneven", "vision", "discs", "letter", "parent", "cal"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replay", action="store_true")
    audit(**vars(p.parse_args()))
