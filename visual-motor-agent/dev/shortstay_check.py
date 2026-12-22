"""Task 00369. Audit short-run admission, unique retained writes and optimizer replacement."""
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
import temper_check as C
import transition_check as T
import twokeys_check as K
import uneven_check as U
import vectors_check as V
import veto_check as Q
import writer_check as W

IDLE, FIRST = 4, 8
RECORDING = {
    "frames.npy": "d2f95b21be524681511193aa5a6455ecc685b5cb6323e5d08b52221b4ca0b05a",
    "stream.npz": "804bb4f24f01523e931461c95898380333a046448d28ce0be696748039fc814a",
    "clips.npy": "aef240c0b11dee9bd168172c3bf3c4a51cdc59faf23851a852818238ac8df3ce",
    "loss.npy": "a33f1e8c32e8a2b2511f1144ce4cd81413961afd520240295ed436016f62d960",
    "summary.json": "cecd1f243ef2f7b0ae3e44c10421482f2ba1612426babe668409ab63798e0ab0",
}
SELECTION = "211e791838360024a9b22b6f1b24450cf27642384531cc802aa6743d03c17bad"
TRAIN = "f9e54812db09d27da882c79c505e0b22b2d0ed8b2a6dca3be7acc4f7212266ce"
EVENTS = "0ed1ea0fe4982210625f8159aa607cdbc92af7e534e2ab244806888c3b32075a"
ENDPOINTS = {
    6000: ("a878da3a1ef2363fca812b081e93c8c2b20a714c464c58ad9eaf7fea71b808fc",)*2,
    48000: ("acb84961b476fabbb9add91660e7c7788d8144bd05761c329a51ad05c4023eed",
            "1ff84c77bd3422e9bed185f70703f1bfcbae01ad777d200ad28c1514f97af613"),
}


def ledger(prior, writes):
    """Add only the first 8 source rows for runs that have not already retained 32."""
    joined = np.r_[prior, writes]
    n = len(prior)
    plan = H.ledger(joined, IDLE)
    rows = dict(zip(plan["tick"].tolist(), plan["slot"], strict=True))
    for a, b, j in H.spans(joined, IDLE):
        if a < n or b-a < FIRST:
            continue
        rows[a+FIRST] = j
        if 32 <= b-a < 64:
            plan["status"][a:a+FIRST] = H.STORED
            plan["confirmed"][j] = max(a+FIRST, plan["confirmed"][j] or 0)
        if b == len(joined) and b-a < 32:
            plan["pending"] = a+FIRST
    plan["tick"] = np.array(sorted(rows), np.int64)
    plan["slot"] = np.array([rows[t] for t in plan["tick"]], np.uint8)
    return plan


def admission(prior, writes, labels):
    """Prospective safety test over the entire schedule before scoring either horizon."""
    plan = ledger(prior, writes)
    stored = plan["status"][len(prior):] == H.STORED
    past = np.lib.stride_tricks.sliding_window_view(np.r_[np.full(31, 5), labels], 32)
    pure = (past == labels[:, None]).all(1)
    wrong = writes != R.SLOT[labels]
    edges = np.r_[0, np.flatnonzero(np.diff(labels))+1, len(labels)]
    entries = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        if b-a == 96 and R.SLOT[labels[a]] != IDLE:
            entries.append(dict(start=int(a+1), world=R.WORLDS[labels[a]],
                                count=int((stored & pure & ~wrong)[a:b].sum())))
    retained = sum(x["count"] > 0 for x in entries)
    bad = int((stored & (wrong | ~pure)).sum())
    return dict(visits=entries, retained=retained, unsafe=bad,
                passed=len(entries) == 4 and retained >= 3 and not bad)


def inputs(uneven, repack, parent, cal, discs, old, prior, ticks):
    for path, digest in RECORDING.items():
        require(A.digest(uneven/path) == digest, "Changed certified "+path)
    movie, clips, loss = (np.load(uneven/(k+".npy"), mmap_mode="r") for k in ("frames", "clips", "loss"))
    order, lengths, labels = U.timeline()
    with np.load(uneven/"stream.npz") as f:
        for k, x in zip(("order", "lengths", "labels"), (order, lengths, labels), strict=True):
            np.testing.assert_array_equal(f[k], x, strict=True)
    limits = E.training(discs)
    require(limits == json.loads((cal/"bounds.json").read_text()), "Changed threshold")
    n = ticks[-1]
    certified = E.archived(uneven/"Quarter"/"selection.npz", SELECTION)
    test = admission(prior, certified["writes"], labels)
    require(test["passed"], "Failed prospective visit screen")
    flags = loss[:n].sum(1) > limits["thresholds"]["Maximum"]
    record, planned = R.router(old, A.features(clips[:n+28], n), flags, ticks)
    record["writes"] = planned["Replace"]
    cases = E.archived(parent/"keys.npz", E.KEYS)
    keys = {w: cases[w] for w in ("A", "D", "Discs")}
    for w, name in (("F", "nearby_keys.npy"), ("E", "letter_keys.npy"), ("Breakout", "breakout_keys.npy")):
        require(A.digest(repack/name) == A.digest(uneven/name) == D.SHA[name], "Different query "+w)
        keys[w] = np.load(uneven/name)
    D.lookup(record, keys)
    require(set(record) == set(certified), "Wrong selection fields")
    for k, x in record.items():
        earlier = certified[k][:len(x)] if x.ndim else certified[k]
        if k in ("threshold", "similarity", "sums"):
            np.testing.assert_allclose(x, earlier, atol=1.e-7, rtol=1.e-6, strict=True)
        else:
            np.testing.assert_array_equal(x, earlier, strict=True)
    return movie, labels, record, test


def timeline(writes, ticks, active, age, residents, committed, live):
    """Reconstruct clocks in logical slot order, including a 24-step second promotion."""
    owner = list(map(int, residents))
    slow = np.zeros(IDLE, np.int64)
    slow[owner] = committed
    clock = int(live)
    fresh = False
    cold = np.zeros(len(writes), bool)
    evicted = np.full(len(writes), IDLE, np.uint8)
    history = np.empty((len(writes), 2), np.uint8)
    checkpoints = {}

    def save(t):
        shown, visible = slow.copy(), owner.copy()
        if active != IDLE:
            shown[active] = clock
            if active not in visible:
                visible[0] = active
        checkpoints[t] = dict(active=active, run=age, slow=slow.copy(), live=shown,
                              resident=np.asarray(owner, np.int64), visible=np.asarray(visible, np.int64))
    save(0)
    for i, target in enumerate(map(int, writes)):
        if target != active:
            active, age, fresh = target, 0, True
            if active != IDLE:
                cold[i] = active not in owner
                clock = int(slow[active]) if not cold[i] else 0
        if active != IDLE:
            clock += 1
            age += 1
            if age % 32 == 0 and (fresh or age >= 64):
                if active in owner:
                    owner.remove(active)
                else:
                    evicted[i] = owner.pop(0)
                    slow[evicted[i]] = 0
                owner.append(active)
                slow[active] = clock-(24 if age == 32 else 32)
        history[i] = owner
        if i+1 in ticks:
            save(i+1)
    return dict(cold=cold, evicted=evicted, residents=history), checkpoints


def trace(folder, repack, source, ticks, movie, record, writes, mask):
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm=folder.name, source=source, seed=U.SEED, first=FIRST, saves=list(ticks), source_arm="Cede",
                    resume_sha256=A.digest(repack/"Cede"/"48000.npz"), lr=A.LR,
                    cold_lr=C.COLD, private=15808, shared=2683392, block=H.BLOCK)
    require(set(info) == set(expected) | {"device", "cuda", "torch"} and
            all(info[k] == v for k, v in expected.items()), "Wrong settings")
    K.selection(folder/"selection.npz", dict(record, writes=writes))
    selected = np.load(folder/"cold_rate.npy")
    np.testing.assert_array_equal(selected, mask, strict=True)
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"sha256", "losses", "chosen"}, "Wrong training fields")
        digest = hashlib.sha256(movie[:len(writes)+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(digest, np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], writes, strict=True)
        losses = f["losses"]
    active = writes < R.IDLE
    require(losses.shape == (len(writes), 2) and losses.dtype == np.float32 and np.isfinite(losses).all()
            and (losses[active] >= 0).all() and (losses[~active] == -1).all(), "Bad losses")
    return losses, selected, info["device"]


def events(folder, prior, writes, ticks, opening, hashes):
    prior_plan = H.ledger(prior, IDLE)
    logs, points = timeline(writes, ticks, prior_plan["active"], prior_plan["run"],
                            (1, 3), opening[1][2], opening[0][2][1])
    with np.load(folder/"events.npz") as f:
        require(set(f) == set(logs), "Unexpected event fields")
        for k, v in logs.items():
            np.testing.assert_array_equal(f[k], v, strict=True, err_msg=k)
    plan = ledger(prior, writes)
    mask = plan["tick"] > len(prior)
    emitted = plan["tick"][mask]
    with np.load(folder/"blocks.npz") as f:
        require(set(f) == {"tick", "slot", "sha256", "values_sha256"}, "Wrong snapshot log fields")
        np.testing.assert_array_equal(f["tick"], emitted-len(prior), strict=True)
        np.testing.assert_array_equal(f["slot"], plan["slot"][mask], strict=True)
        for k in ("sha256", "values_sha256"):
            require(f[k].shape == (len(emitted), 32) and f[k].dtype == np.uint8, "Bad block digest")
        combined = hashes | dict(zip(emitted.tolist(), f["sha256"], strict=True))
        values = dict(zip(emitted.tolist(), f["values_sha256"], strict=True))
    return logs, points, combined, values


def snapshots(folder, ids, ticks, opening, prior, writes, hashes, values, points):
    origin = H.ledger(prior, IDLE)
    visible, slow, pending = {}, {}, {}
    for t in ticks:
        plan = ledger(prior, writes[:t])
        info = points[t]
        require(info["active"] == plan["active"] and info["run"] == plan["run"], "Wrong run lifetime")
        owners, shown = info["resident"], info["visible"]
        slow[t] = D.state(folder/f"slow_{t}.npz", ids, owners, info["slow"])
        visible[t] = D.state(folder/f"{t}.npz", ids, shown, info["live"])
        # The interval from the last committed point to a pending snapshot can
        # be 8 or 24 on a new activation, then 32 for every later one.
        expected = info["slow"].copy()
        if plan["pending"] is not None:
            gap = info["live"][plan["active"]]-(len(prior)+t-plan["pending"])-expected[plan["active"]]
            require(gap in (8, 24, 32), "Bad pending interval")
            expected[plan["active"]] += gap-32
        pending[t] = H.pending_state(folder/f"pending_{t}.npz", len(ids), plan, expected, hashes)
        for j, when in enumerate(plan["confirmed"]):
            if when in values:
                R.verify_value(slow[t][0][j], values[when])
            elif when == origin["pending"]:
                np.testing.assert_array_equal(slow[t][0][j], opening[2][0], strict=True)
            else:
                require(when == origin["confirmed"][j], "Unknown confirmation")
                np.testing.assert_array_equal(slow[t][0][j], opening[1][0][j], strict=True)
            if j in owners:
                state = D.row(slow[t], j, owners)
                if when is None:
                    T.equal_state(state, D.row(opening[1], j, [1, 3]))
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


def activations(writes, logs):
    interrupted, pending = np.zeros((2, len(writes)), bool)
    for a, b, _ in H.spans(writes, R.IDLE):
        if logs["cold"][a]:
            evictions = np.flatnonzero(logs["evicted"][a:b] < R.IDLE)
            if b-a < 32:
                require(not len(evictions), "Cold optimizer evicted before confirmation")
                (pending if b == len(writes) else interrupted)[a] = True
            else:
                np.testing.assert_array_equal(evictions, [31])
    require(logs["cold"].sum() == interrupted.sum()+pending.sum()+(logs["evicted"] < R.IDLE).sum(),
            "Inconsistent eviction count")
    return interrupted, pending


def coverage(prior, writes, raw, labels, logs):
    n = len(writes)
    y = labels[:n]
    pure = (np.lib.stride_tricks.sliding_window_view(np.r_[np.full(31, 5), y], 32) == y[:, None]).all(1)
    plan = ledger(prior, writes)
    status = plan["status"][len(prior):]
    active = writes < R.IDLE
    wrong = active & (writes != R.SLOT[y])
    accepted = raw != Q.REFUSE
    stored = status == H.STORED
    interrupted, pending = activations(writes, logs)

    def counts(ix):
        def count(mask):
            return int((ix & mask).sum())
        return dict(total=int(ix.sum()), refused=count(~accepted), accepted=count(accepted),
                    wrong_key=count(accepted & (raw != R.KEY[y])), writes=count(active),
                    wrong_write=count(wrong), wrong_committed=count(wrong & stored),
                    correct_committed=count(~wrong & stored), cold=count(logs["cold"]),
                    failed_cold=count(interrupted), pending_cold=count(pending),
                    evictions=count(logs["evicted"] < R.IDLE), **H.counts(status[ix]))

    by_world = {w: counts(pure & (y == i)) for i, w in enumerate(R.WORLDS)}
    times = np.arange(n)
    visits = []
    edges = np.r_[0, 1+np.flatnonzero(np.diff(y)), n]
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        ix = (times >= a) & (times < b)
        visits.append(dict(start=int(a+1), end=int(b), length=int(b-a), source=R.WORLDS[y[a-1]] if a else "F",
                           world=R.WORLDS[y[a]], pure=counts(ix & pure), mixed=counts(ix & ~pure),
                           complete=bool(b < n or n == len(labels) or labels[n] != y[-1])))
    by_length = {}
    for size in U.DURATIONS:
        v = [q for q in visits if q["complete"] and q["length"] == size
             and q["world"] not in ("A", "Discs")]
        if v:
            by_length[str(size)] = dict(visits=len(v), without_correct=sum(q["pure"]["correct_committed"] == 0 for q in v),
                                        correct=sum(q["pure"]["correct_committed"] for q in v),
                                        mixed=sum(q["mixed"]["committed"] for q in v))
    access = (all(by_world[k]["correct_committed"] for k in ("D", "E", "F", "Breakout"))
              and not (stored & (~pure | wrong)).any())
    inherited = H.ledger(prior, R.IDLE)["status"] == H.LIVE
    return dict(coverage=by_world, visits=visits, by_length=by_length, mixed=counts(~pure), pure=counts(pure),
                access=access, cold=int(logs["cold"].sum()), failed_cold=int(interrupted.sum()),
                pending_cold=int(pending.sum()), evictions=int((logs["evicted"] < R.IDLE).sum()),
                cold_by_slot=np.bincount(writes[logs["cold"]], minlength=4).tolist(),
                interrupted_ticks=(np.flatnonzero(interrupted)+1).tolist(),
                inherited_tail=H.counts(plan["status"][:len(prior)][inherited]), **H.counts(status))


def replay_short(codec, net, base, ids, prior, writes, movie, costs, saved, hashes, values, logs, rates, points):
    """Reconstruct each newly retained visit, including both the 8 and 32 endpoints."""
    n = len(prior)

    def advance(a, b, state):
        for t in sorted({k-n for k in values if n+a < k <= n+b} | {b}):
            lr = C.COLD if rates[a] else A.LR
            v, m, loss = P.replay(codec, net, base, ids, state, movie[a:t+31].copy(), lr)
            np.testing.assert_array_equal(loss, costs[a:t], strict=True)
            state = v, m, np.int64(state[2]+t-a)
            if n+t in values:
                R.verify_value(v, values[n+t])
                np.testing.assert_array_equal(H.digest(*state), hashes[n+t], strict=True)
            a = t
        return state

    confirmed = []
    for a, b, j in H.spans(writes, IDLE):
        if not (32 <= b-a < 64):
            continue
        t = max(k for k in saved[1] if k <= a)
        when = ledger(prior, writes[:a])["confirmed"][j]
        if when is not None and when > n+t:
            require(points[t]["active"] == j and (writes[t:when-n] == j).all(),
                    "Intervening write before short visit")
            state = advance(t, when-n, D.row(saved[0][t], j, points[t]["visible"]))
        elif logs["cold"][a]:
            state = saved[1][t][0][j], None, None
        else:
            state = D.row(saved[1][t], j, points[t]["resident"])
        # A recently updated specialist may have been evicted again before
        # the short visit. Keep its restored values and clear the optimizer.
        if logs["cold"][a]:
            state = state[0], np.zeros((2, len(ids)), np.float32), np.int64(0)
        advance(a, b, state)
        confirmed.append(a+1)
    return confirmed


def compare(uneven, prior, record, logs, loss, saved):
    path = uneven/"Quarter"
    writes = record["writes"]
    end = len(writes)
    original = E.archived(path/"events.npz", EVENTS)
    earlier = E.archived(path/"training.npz", TRAIN)
    np.testing.assert_array_equal(earlier["chosen"][:end], writes, strict=True)
    normal = H.ledger(np.r_[prior, writes], IDLE)["status"][len(prior):] == H.STORED
    updated = ledger(prior, writes)["status"][len(prior):] == H.STORED
    require(not (normal & ~updated).any(), "Removed original confirmation")
    diff = np.flatnonzero((earlier["losses"][:end] != loss).any(1))
    extra = np.flatnonzero(updated & ~normal)
    if len(diff):
        require(len(extra) and diff[0] > extra[0], "Unexpected early training difference")
    result = dict(extra=int(len(extra)), first_loss_difference=int(diff[0])+1 if len(diff) else None,
                  changed_loss_rows=int(len(diff)), old_evictions=int((original["evicted"][:end] < 4).sum()),
                  old_cold=int(original["cold"][:end].sum()),
                  cold_changes=(np.flatnonzero(original["cold"][:end] != logs["cold"])+1).tolist(),
                  resident_changes=int((original["residents"][:end] != logs["residents"]).any(1).sum()))
    for j, prefix in enumerate(("", "slow_")):
        ref = E.archived(path/f"{prefix}{end}.npz", ENDPOINTS[end][j])
        row = A.changes(saved[j][end], (ref["values"],))
        row["previous_steps"] = ref["steps"].tolist()
        row["previous_resident"] = ref["resident"].tolist()
        result["permanent" if j else "live"] = row
    return result


def audit(out, uneven, repack, vision, discs, letter, parent, cal, workers, replay, arms):
    require(tuple(arms) == ("Quarter",) and workers > 0, "Expected Quarter")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = out/"Quarter"
    with np.load(folder/"training.npz") as f:
        end = len(f["chosen"])
    require(end in ENDPOINTS, "Wrong training length")
    ticks = tuple(t for t in L.SAVES if t <= end)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    old, prior, opening, hashes = R.inherit(repack, ids)
    movie, labels, record, screen = inputs(uneven, repack, parent, cal, discs, old, prior, ticks)
    writes = record["writes"]
    logs, points, joined, values = events(folder, prior, writes, ticks, opening, hashes)
    costs, rates, device = trace(folder, repack, source, ticks, movie, record, writes, C.rates(writes, logs["cold"]))
    saved = snapshots(folder, ids, ticks, opening, prior, writes, joined, values, points)
    changes = compare(uneven, prior, record, logs, costs, saved)
    print("Verified prospective safety gate, routing, clocks and snapshots", screen, changes["extra"], flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
        U.replay_prefix(codec, net, base, ids, prior, opening, movie, writes, costs, saved,
                        joined, values, logs["cold"], rates, points)
        runs = replay_short(codec, net, base, ids, prior, writes, movie, costs, saved, joined, values,
                            logs, rates, points)
        require(len(runs)*8 == changes["extra"], "Missing short activation in replay")
        print("Verified independent replay through 1000 and all additional runs", runs, flush=True)
    common = coverage(prior, writes, record["chosen"], labels, logs)
    common.update(cold_steps=int(rates.sum()), warm_steps=int(((writes < IDLE) & ~rates).sum()))
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    history, etruth = L.questions(L.substitution())
    nearby, ftruth = N.questions(N.rule())
    court, targets = J.open_cases()
    copied = Q.court_counts(J.detect(court[:, -1].copy(), targets, {}))
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth.update(E=etruth, F=ftruth)
    views = N.forecasts(out, repack, saved, base["weights"].numpy()[ids], model, base, ids,
                        history, nearby, court, targets, workers)
    result = U.summarize(folder, repack, ticks, record, saved, views, truth, copied, common, rates)
    earlier = json.loads((uneven/"summary.json").read_text())
    control = earlier["arms"]["Quarter"]
    contrast = C.contrast(result, control, ticks)
    require(result["proceed"] or end == 6000, "Failed accuracy screen")
    result["advance"] = result["advance"] and screen["passed"]
    if end == R.LENGTH:
        require(result["committed"] == control["committed"]+changes["extra"] and
                result["by_length"]["96"]["without_correct"] == 4-screen["retained"],
                "Prospective and actual counts differ")
    trade = any(branch["trade"] for branch in contrast.values()) if end == R.LENGTH else None
    print("Decision, trade, live and permanent failures", result["advance"], trade,
          result["failed"], result["permanent_failed"], flush=True)
    archive(out/"summary.json", dict(arms=dict(Quarter=result), comparison=contrast, changes=changes,
                                     timeline=screen, overlap=earlier["overlap"], first=FIRST, block=32,
                                     device=device, end=end, proceed=result["proceed"], trade=trade,
                                     advance=result["advance"]), False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "uneven", "repack", "vision", "discs", "letter", "parent", "cal"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--arms", nargs="+", choices=("Quarter",), required=True)
    audit(**vars(p.parse_args()))
