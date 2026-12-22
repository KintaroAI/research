"""Task 00378. Audit an uninterrupted arrival at a full, guarded bank."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
import torch

from folio_check import require
from folio_eval import archive
from journey_check import (A, C, D, E, F, H, J, K, L, M, N, P, Q, R, T, U, V,
                           W, X, Y, Z, sum32)

ARMS = ("Full", "Trade")
TICKS = (0, 500, 1000, 3000, 4000, 5000, 6000)
SEED, START, LENGTH, PADDED, IDLE = 378, 52596, 6000, 6016, 5
WORLDS = (*R.WORLDS, "G")
LIVE = "15548ab46deba66abff74776dda9c9adaa3032b1224e5adc3c9323d921179bd1"
PRIOR = {
    "selection.npz":"fca6c17315ecde0bade1b0e082f4c6c8e525c1949a7340b17aa5929a5644c325",
    "training.npz":"6c60d9cd0562ea5824b416946018b65cb0a4c58678aa46377e62a8bcabe7bda0",
    "52596.npz":LIVE,
    "slow_52596.npz":"dde3c0689cce458a9d4396ecc340007687030913126a55282d12dfcf3acef095",
    "pending_52596.npz":"bc641bd2ef194d97aad5e4a5b19617b0b51baff53a3dc63002ff6c48136ead1e",
    "blocks.npz":"8bacbb2b16dfe44d5e0d9bf5b80a48d4dcb3848db5a04a0776278c5bdcb434e5",
    "events.npz":"286f09498562411753d49bae49a9f3e01180d2a11fddf08883a79713f436f943",
    "cold_rate.npy":"be0b68e88d609d420dca1360ad44cb2b43397ee63e93b76bcb6f4ee44a8209f8",
}
FRAMES = "736197f8e5828b02b6c7d59cc393a08eb6522254d28c76f9cdb5f8e92c943aeb"


def inherit(journey, ids):
    folder = journey/"Journey"
    for name, digest in PRIOR.items():
        require(A.digest(folder/name) == digest, "Changed inherited "+name)
    with np.load(folder/"selection.npz") as f, np.load(folder/"training.npz") as trace:
        old = dict(f)
        np.testing.assert_array_equal(old["writes"], trace["chosen"], strict=True)
    # All prior saved optimizer states eventually came from the new stream.
    prior = old["writes"].copy()
    prior[prior == 4] = IDLE
    at = H.ledger(prior, IDLE)
    opening = []
    for name in ("52596.npz", "slow_52596.npz"):
        with np.load(folder/name) as data:
            np.testing.assert_array_equal(data["indices"], ids, strict=True)
            np.testing.assert_array_equal(data["resident"], [2, 3])
            opening.append(tuple(data[k] for k in ("values", "moments", "steps")))
    with np.load(folder/"pending_52596.npz") as data:
        require(data["active"] == at["active"] == 3 and data["run"] == at["run"] == 262,
                "Wrong active continuation")
        opening.append(tuple(data[k] for k in ("values", "moments", "step")))
    with np.load(folder/"blocks.npz") as data:
        hashes = dict(zip(data["tick"].tolist(), data["sha256"], strict=True))
    for j in (2, 3):
        np.testing.assert_array_equal(H.digest(*D.row(opening[1], j, [2, 3])), hashes[at["confirmed"][j]])
    np.testing.assert_array_equal(H.digest(*opening[2]), hashes[at["pending"]])
    require(np.load(folder/"cold_rate.npy")[-1] and old["age"][-1] == 262 and
            old["chosen"][-1] == 4 and old["ticks"][-1] == START, "Lost inherited cold F run")
    return old, prior, opening, hashes


def rule():
    successor = N.X.NEXT.copy()
    # Change the arrows entering, between and leaving the two exchanged symbols.
    a, b, c, d = N.X.CYCLE[7:11]
    successor[[a, c, b]] = c, b, d
    require(np.count_nonzero(successor != N.X.NEXT) == 3 and
            np.count_nonzero(successor != N.rule()) == 6, "Wrong G conflicts")
    return successor


def recording(out, journey, successor):
    require(A.digest(journey/"frames.npy") == FRAMES, "Different incoming stream")
    source = np.load(journey/"frames.npy", mmap_mode="r")
    frames = np.load(out/"frames.npy", mmap_mode="r")
    require(frames.shape == (PADDED+31, 64, 64) and frames.dtype == np.uint8, "Invalid frame count")
    np.testing.assert_array_equal(frames[:31], source[START:START+31], strict=True)
    require((frames[LENGTH+31:] == frames[LENGTH+30]).all(), "Wrong alignment suffix")
    boards = np.empty((12, 16), np.uint8)
    phase = np.empty(12, np.uint8)
    for i in range(12):
        boards[i] = np.random.default_rng([SEED, i, 0]).permutation(16)
        phase[i] = np.random.default_rng([SEED, i, 1]).integers(7)
        pages = N.G.pixels(L.orbit(boards[i], successor))
        start = 31+500*i
        expected = pages[((np.arange(500)+phase[i])//7) % 16]
        np.testing.assert_array_equal(frames[start:start+500], expected, strict=True)
    with np.load(out/"stream.npz") as data:
        expected = dict(boards=boards, phase=phase, length=np.int64(LENGTH), padding=np.int64(PADDED-LENGTH))
        require(set(data) == set(expected), "Unexpected stream fields")
        for k, arr in expected.items():
            np.testing.assert_array_equal(data[k], arr, strict=True)
    return frames


def questions(court, successor):
    yield from R.questions(court)
    ages = (np.arange(-23, 9)[None, :]+np.arange(7)[:, None])//7
    orbit = L.orbit(N.G.grids(), successor)
    yield "G", N.G.pixels(orbit[ages].transpose(0, 2, 1, 3).reshape(896, 32, 16))


def observations(out, model, movie, workers):
    clips = np.load(out/"clips.npy", mmap_mode="r")
    loss = np.load(out/"loss.npy", mmap_mode="r")
    require(clips.shape == (PADDED+28, 64, 4, 4) and clips.dtype == np.float32 and
            loss.shape == (PADDED, 2) and loss.dtype == np.float32 and np.isfinite(loss).all() and
            np.isfinite(clips).all() and (loss >= 0).all(), "Bad visual features")

    @torch.inference_mode()
    def encode(i):
        ix = np.arange(i, min(i+384, len(clips)))[:, None]+np.arange(4)
        expected = model.codes(torch.from_numpy(movie[ix]))[:, 0].numpy()
        np.testing.assert_array_equal(clips[i:i+len(ix)], expected, strict=True)

    @torch.inference_mode()
    def verify(i):
        Z.probe_batch(model, movie[i:i+95], clips[i:i+92], loss[i:i+64], np.empty((64, 4096)), 0)

    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        list(pool.map(encode, range(0, len(clips), 384)))
        list(pool.map(verify, range(0, PADDED, 64)))
    return clips[:LENGTH+28], loss[:LENGTH]


def route(features, flags, old, trade, ticks=TICKS):
    """Reconstruct inherited, pending and newly confirmed key contributions."""
    n = len(flags)
    s, c, h, m = (old[k][-1].copy() for k in D.FIELDS)
    m[m == 4] = IDLE
    size = s.shape[1]
    history = np.r_[old["chosen"][-31:], np.full(n, Q.REFUSE, np.uint8)]
    writes = np.full(n, IDLE, np.uint8)
    requests, rescued, split, rejected, incorporated, promoted = np.zeros((6, n), bool)
    agreement, required, similarity, threshold = np.full((4, n), -1.)
    owner, event, block, tests = -1, None, [], []
    previous = int(old["writes"][-1])
    work, pending = (old[k][-1].copy() for k in ("work", "pending"))
    age, count, last = (int(old[k][-1]) for k in ("age", "flags", "pending_flags"))

    def snapshot():
        total = sum32(block, size)
        pad = 6-len(s)
        require(not block or not age, "Simultaneous write and refusal")
        return dict(sums=np.pad(s, ((0, pad), (0, 0))), counts=np.pad(c, (0, pad)),
                    high=np.pad(h, (0, pad)), mapping=np.pad(m, (0, pad), constant_values=Q.REFUSE),
                    work=total if block else work.copy(), pending=pending.copy(), age=age,
                    flags=count, pending_flags=last, waiting=len(block), agreement_sum=total)

    saved = [snapshot()]
    for i, (x, flag) in enumerate(zip(features, flags, strict=True)):
        j, similarity[i], threshold[i], rescued[i] = X.admit(x, flag, s, c, h, history[i+30])
        requests[i] = trade and owner < 0 and flag and j == Q.REFUSE
        if requests[i]:
            block.append(x.copy())
            if len(block) == 32:
                k, a, b = C.test_block(block, s, c, h)
                agreement[i], required[i], rejected[i] = a, b, a < b
                tests.append(dict(first=i-30, last=i+1, parent=int(m[k]), agreement=a,
                                  required=b, rejected=bool(rejected[i])))
                block.clear()
                if not rejected[i]:
                    owner, event, split[i] = int(m[k]), i, True
                    require(owner < 4 and (writes[i-31:i] == IDLE).all(), "Invalid trade")
                    m[0] = IDLE
                    j, m = 5, np.r_[m, np.uint8(4)]
                    s = np.vstack((s, np.zeros_like(s[0])))
                    c, h = np.r_[c, np.int64(0)], np.r_[h, np.int64(0)]
        else:
            block.clear()
        history[i+31] = j
        if j != Q.REFUSE and m[j] < IDLE:
            start = i if event is None else max(i, event+31)
            if (history[start:i+32] == j).all():
                writes[i] = m[j]
        if writes[i] != previous:
            work.fill(0)
            pending.fill(0)
            age = count = last = 0
        previous = writes[i]
        if previous < IDLE:
            age += 1
            if split[i]:
                s[j] += x
                c[j] += 1
                h[j] += flag
                incorporated[i] = True
            else:
                work += x
                count += int(flag)
            if age % 32 == 0:
                if age > 32:
                    s[j] += pending
                    c[j] += 32-int(event is not None and i == event+63 and j == 5)
                    h[j] += last
                    promoted[i] = True
                    incorporated[max(0, i-63):max(0, i-31)] = True
                pending = work
                work = np.zeros_like(pending)
                last, count = count, 0
        if i+1 in ticks:
            saved.append(snapshot())
    fields = {k:np.stack([snap[k] for snap in saved]) for k in saved[0]}
    data = dict(**fields, ticks=np.asarray(ticks, np.int64), chosen=history[31:], writes=writes,
                similarity=similarity, threshold=threshold, rescued=rescued, split=split,
                parent=np.int64(owner), cede=np.zeros(n, bool), requests=requests, promoted=promoted,
                held=requests & ~split, agreement=agreement, required=required, rejected=rejected,
                incorporated=incorporated)
    return data, tests


def trace(folder, source, record, movie):
    expected = dict(arm=folder.name, source=source, source_arm="Journey", resume_sha256=LIVE,
                    saves=list(TICKS), seed=SEED, private=15808, shared=2683392, block=32,
                    lr=A.LR, cold_lr=M.COLD)
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"device", "torch", "cuda"} and
            all(info[k] == v for k, v in expected.items()), "Incorrect settings")
    w = record["writes"]
    with np.load(folder/"training.npz") as data:
        require(set(data) == {"chosen", "losses", "sha256"}, "Invalid training fields")
        np.testing.assert_array_equal(data["chosen"], w, strict=True)
        raw = np.frombuffer(hashlib.sha256(movie).digest(), np.uint8)
        np.testing.assert_array_equal(data["sha256"], raw, strict=True)
        loss = data["losses"]
    require(loss.shape == (len(w), 2) and loss.dtype == np.float32 and np.isfinite(loss).all()
            and (loss[w == IDLE] == -1).all() and (loss[w < IDLE] >= 0).all(), "Invalid update evidence")
    return loss, info["device"]


def timeline(writes, event, owner, ticks=TICKS):
    """Reconstruct resident identity, logical clocks, and uninterrupted cold-rate runs."""
    active, age, clock, reduced = 3, 262, 262, True
    resident = [2, 3]
    steps = np.array([0, 0, 2112, 224], np.int64)
    cold, rates = np.zeros((2, len(writes)), bool)
    evicted = np.full(len(writes), IDLE, np.uint8)
    owners = np.full((len(writes), 2), IDLE, np.uint8)
    checkpoints = {}

    def save(t):
        visible, live = resident.copy(), steps.copy()
        if active < IDLE:
            live[active] = clock
            if active not in visible:
                visible[0] = active
        checkpoints[t] = dict(resident=np.array(resident, np.int64), visible=np.array(visible, np.int64),
                              slow=steps.copy(), live=live, active=active, run=age, cold_rate=reduced)

    save(0)
    for i, j in enumerate(map(int, writes)):
        if i+1 == event:
            require(j == 4 and active == IDLE and 0 <= owner < 4, "Invalid release")
            if owner in resident:
                resident = [4]
                steps = np.r_[np.zeros(4, np.int64), steps[owner]]
            else:
                resident = resident[-1:]
                remaining = steps[resident[0]]
                steps = np.zeros(5, np.int64)
                steps[resident[0]] = remaining
        if active != j:
            active, age = j, 0
            cold[i] = reduced = active < IDLE and active not in resident
            if active < IDLE:
                clock = int(steps[active])
        if active < IDLE:
            rates[i] = reduced
            clock += 1
            age += 1
            if age >= 64 and not age % 32:
                if active in resident:
                    resident.remove(active)
                else:
                    evicted[i] = resident.pop(0)
                    steps[evicted[i]] = 0
                resident.append(active)
                steps[active] = clock-32
        owners[i, :len(resident)] = resident
        if i+1 in ticks:
            save(i+1)
    return dict(cold=cold, evicted=evicted, residents=owners), rates, checkpoints


def events(folder, prior, old_hashes, record, event):
    w = record["writes"]
    logs, rates, points = timeline(w, event, int(record["parent"]))
    with np.load(folder/"events.npz") as data:
        require(set(data) == set(logs), "Wrong event fields")
        for k in logs:
            np.testing.assert_array_equal(logs[k], data[k], strict=True, err_msg=k)
    np.testing.assert_array_equal(rates, np.load(folder/"cold_rate.npy"), strict=True)
    n = len(prior)
    plan = H.ledger(np.r_[prior, w], IDLE)
    keep = plan["tick"] > n
    times = plan["tick"][keep]
    with np.load(folder/"blocks.npz") as data:
        require(set(data) == {"tick", "slot", "sha256", "values_sha256"}, "Wrong snapshot fields")
        np.testing.assert_array_equal(data["tick"], times-n, strict=True)
        np.testing.assert_array_equal(data["slot"], plan["slot"][keep], strict=True)
        for k in ("sha256", "values_sha256"):
            require(data[k].shape == (len(times), 32) and data[k].dtype == np.uint8, "Wrong hashes")
        hashes = old_hashes | dict(zip(times.tolist(), data["sha256"], strict=True))
        values = dict(zip(times.tolist(), data["values_sha256"], strict=True))
    return logs, rates, points, hashes, values


def pending(path, width, info, when, hashes, block=32):
    with np.load(path) as data:
        require(set(data) == {"active", "run", "values", "moments", "step", "cold_rate"},
                "Wrong pending fields")
        for k in ("active", "run", "cold_rate"):
            np.testing.assert_array_equal(data[k], np.asarray(info[k]), strict=True, err_msg=k)
        v, m, step = data["values"], data["moments"], data["step"]
    require(v.shape == (width,) and m.shape == (2, width) and v.dtype == m.dtype == np.float32
            and step.dtype == np.int64 and step.shape == () and np.isfinite(v).all()
            and np.isfinite(m).all() and (m[1] >= 0).all(), "Wrong pending snapshot")
    if when is None:
        require(not v.any() and not m.any() and step == 0, "Pending state after interruption")
    else:
        require(step == info["slow"][info["active"]]+block, "Wrong pending clock")
        np.testing.assert_array_equal(H.digest(v, m, step), hashes[when], strict=True)
    return v, m, np.int64(step)


def snapshots(folder, ids, opening, prior, record, event, points, hashes, values):
    n = len(prior)
    joined = np.r_[prior, record["writes"]]
    root = H.ledger(prior, IDLE)
    if event:
        parent = int(record["parent"])
        born = H.ledger(joined[:n+event-1], IDLE)["confirmed"][parent]
    live, slow, queued = {}, {}, {}
    for t in TICKS:
        plan = H.ledger(joined[:n+t], IDLE)
        point = points[t]
        require((point["active"], point["run"]) == (plan["active"], plan["run"]), "Wrong active run")
        resident, visible = point["resident"], point["visible"]
        slow[t] = D.state(folder/f"slow_{t}.npz", ids, resident, point["slow"])
        live[t] = D.state(folder/f"{t}.npz", ids, visible, point["live"])
        queued[t] = pending(folder/f"pending_{t}.npz", len(ids), point, plan["pending"], hashes)
        for j in range(len(point["slow"])):
            when = plan["confirmed"][j]
            source = j
            if j == 4 and when is None:
                source, when = parent, born
            if when in values:
                R.verify_value(slow[t][0][j], values[when])
            elif when == root["pending"]:
                np.testing.assert_array_equal(slow[t][0][j], opening[2][0], strict=True)
            else:
                require(when == root["confirmed"][source], "Unknown confirmation")
                np.testing.assert_array_equal(slow[t][0][j], opening[1][0][source], strict=True)
            if j in resident:
                np.testing.assert_array_equal(H.digest(*D.row(slow[t], j, resident)), hashes[when], strict=True)
            if plan["active"] != j:
                np.testing.assert_array_equal(live[t][0][j], slow[t][0][j], strict=True)
                if j in visible:
                    T.equal_state(D.row(live[t], j, visible), D.row(slow[t], j, resident))
        if plan["pending"] == n+t:
            T.equal_state(D.row(live[t], plan["active"], visible), queued[t])
    for branch, state in zip((live, slow, queued), opening, strict=True):
        T.equal_state(branch[0], state)
    return live, slow, queued


def replay_all(codec, net, base, ids, prior, opening, movie, record, event, loss,
               saved, logs, rates, points, hashes, values):
    """Recreate every optimizer step on ordinary tensors, including the inherited F tail."""
    w = record["writes"]
    n, joined = len(prior), np.r_[prior, w]
    root = H.ledger(prior, IDLE)
    trajectory = {root["pending"]: opening[2]}
    if event:
        owner = int(record["parent"])
        born = H.ledger(joined[:n+event-1], IDLE)["confirmed"][owner]

    def state(j, when, cold=False):
        if j == 4 and when is None:
            j, when = owner, born
        if when in trajectory:
            current = trajectory[when]
        else:
            require(when == root["confirmed"][j], "Unknown optimizer source")
            current = D.row(opening[1], j, [2, 3]) if j in (2, 3) else (opening[1][0][j], None, None)
        if cold:
            return current[0], np.zeros((2, len(ids)), np.float32), np.int64(0)
        require(current[1] is not None, "Missing moments for a warm activation")
        return current

    count = 0
    for a, b, j in H.spans(w, IDLE):
        if not a and j == root["active"]:
            start = D.row(opening[0], j, [2, 3])
        else:
            when = H.ledger(joined[:n+a], IDLE)["confirmed"][j]
            start = state(j, when, logs["cold"][a])
        require((rates[a:b] == rates[a]).all(), "Changed learning rate mid-run")
        lr = M.COLD if rates[a] else A.LR
        stops = {k-n for k in values if n+a < k <= n+b} | {b}
        stops.update(t for t in TICKS if a < t <= b)
        for stop in sorted(stops):
            v, m, error = P.replay(codec, net, base, ids, start, movie[a:stop+31].copy(), lr)
            np.testing.assert_array_equal(error, loss[a:stop], strict=True, err_msg=f"Ticks {a+1}-{stop}")
            start = trajectory[n+stop] = v, m, np.int64(start[2]+stop-a)
            if n+stop in hashes:
                np.testing.assert_array_equal(H.digest(*start), hashes[n+stop], strict=True)
                R.verify_value(v, values[n+stop])
            count += stop-a
            a = stop
    require(count == int((w < IDLE).sum()), "Incomplete replay")
    for t in TICKS[1:]:
        plan = H.ledger(joined[:n+t], IDLE)
        for branch, field in enumerate(("visible", "resident")):
            residents = points[t][field]
            for j in residents:
                expected = (trajectory[n+t] if branch == 0 and j == plan["active"]
                            else state(j, plan["confirmed"][j]))
                T.equal_state(D.row(saved[branch][t], j, residents), expected)
        if plan["pending"] is not None:
            T.equal_state(saved[2][t], trajectory[plan["pending"]])
    return count


def forecasts(out, journey, saved, model, base, ids, histories, court, targets, workers):
    """Share CPU probes across all occurrences of each distinct private vector."""
    inputs = L.probes(model, histories["E"])
    inputs["Breakout"] = J.probes(model, court)["Breakout"]
    with torch.inference_mode():
        index = inputs["E"][0]
        for w in ("F", "G"):
            frames = torch.from_numpy(N.G.pixels(histories[w][index]))
            inputs[w] = (index, model.codes(frames[:, :16]), model.codes(frames[:, 16:]),
                         frames[:, 16:].double()/255, model.codes(frames))
    views, private, originals = {}, {}, set()
    for arm, states in saved.items():
        for k, branch in enumerate(states[:2]):
            for t, point in branch.items():
                names = []
                for v in (*point[0], base["weights"].numpy()[ids]):
                    token = Q.fingerprint(v)
                    private[token] = v
                    names.append(token)
                views[arm, k, t] = names
                if not t:
                    originals.update(names)
    directory = out/"forecasts"
    require({p.stem for p in directory.glob("*.npz")} == set(private), "Wrong forecast inventory")
    cache = threading.local()

    @torch.no_grad()
    def check(token):
        if not hasattr(cache, "model"):
            cache.model = copy.deepcopy(model)
        weights = base["weights"].index_copy(0, torch.from_numpy(ids), torch.from_numpy(private[token]))
        cpu = V.predict_cpu(cache.model, inputs, weights)
        with np.load(directory/f"{token}.npz") as f:
            data = dict(f)
        if token in originals:
            with np.load(journey/"forecasts"/f"{token}.npz") as old:
                require(set(data) == set(old) | {"G_loss", "G_pixels", "G_sample"}, "Bad opening fields")
                for k in old:
                    np.testing.assert_array_equal(data[k], old[k], strict=True, err_msg=k)
        decoded = {}
        for name in ("Breakout", "F", "G"):
            motion = name == "Breakout"
            n, rows, horizon = (1024, [0], 7) if motion else (896, [0, 384], 6)
            ii, error, expected = cpu.pop(name)
            cost, pixels, sample = (data.pop(name+"_"+k) for k in ("loss", "pixels", "sample"))
            require(cost.shape == (n, 2) and cost.dtype == np.float32 and (cost >= 0).all()
                    and np.isfinite(cost).all() and pixels.shape == (n, 64, 64)
                    and pixels.dtype == np.uint8 and sample.shape == (len(rows), 8, 64, 64)
                    and sample.dtype == np.uint8, "Invalid additional forecast")
            np.testing.assert_array_equal(sample[:, horizon], pixels[rows], strict=True)
            alias = "Discs" if motion else name
            checked = {alias+"_"+k:v[None] for k, v in zip(("loss", "pixels", "sample"),
                                                            (cost, pixels, sample), strict=True)}
            V.check_candidates(checked, {alias:(ii, error[None], expected[None])}, name+"_"+token[:12])
            hits = J.detect(pixels, targets, {}) if motion else W.decode(name, pixels, {})[0]
            decoded[name] = cost.sum(1), hits
        return decoded | Y.decode(data, cpu, token[:12])

    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        decoded = dict(zip(private, pool.map(check, private), strict=True))
    return {key:[decoded[name] for name in names] for key, names in views.items()}


def joint(answers, truth):
    """Each matched board has two disjoint sets of three conflicting letters."""
    dg, df = (truth["D"] != truth[k] for k in ("G", "F"))
    fg = dg | df
    require((dg.sum(1) == 3).all() and (df.sum(1) == 3).all() and not (dg & df).any()
            and np.array_equal(fg, truth["G"] != truth["F"]), "Wrong conflict positions")
    d, f, g = (answers[k] == truth[k] for k in ("D", "F", "G"))
    pairs = dict(DG=int(np.count_nonzero(d[dg] & g[dg])), FG=int(np.count_nonzero(f[fg] & g[fg])),
                 DFG=int(np.count_nonzero(d[fg] & f[fg] & g[fg])))
    pct = dict(G=100*float(g.mean()), G_conflict=100*float(g[dg].mean()), D_on_G=100*float(d[dg].mean()))
    for k, value in pairs.items():
        pct[k] = 100*value/int((dg if k == "DG" else fg).sum())
    return pairs, pct


def scores(slots, keys, truth, copied):
    result = N.scores(slots, keys, truth, copied)
    worlds = ("D", "F", "G")
    automatic = {w:np.stack([s[w][0] for s in slots]).argmin(0) for w in worlds}
    choices = dict(Key=keys, Auto=automatic)
    for j, name in enumerate(Q.FORCED[:len(slots)]):
        choices[name] = dict.fromkeys(worlds, np.full(896, j, int))
    answers = {w:np.stack([s[w][1] for s in slots]) for w in worlds}
    for name, which in choices.items():
        selected = {w:answers[w][which[w], np.arange(896)] for w in worlds}
        counts, pct = joint(selected, truth)
        result[name].update(counts)
        result[name]["pct"].update(pct)
        result[name]["choice"]["G"] = np.bincount(which["G"], minlength=len(slots)).tolist()
    return result


def budget(state, record, index):
    """Only occupied keys and optimizer history rows are persistent in the learner."""
    values, moments, clocks = state
    n = len(values)
    used = record["counts"][index] > 0
    require(n in (4, 5) and used.sum() == n+1 and len(clocks) == len(moments) == 6-n,
            "Incorrect physical storage")
    centers = record["sums"][index, used]
    guards = [record[k][index] for k in ("work", "pending")]
    require(all(x.dtype == np.float32 for x in (centers, values, moments, *guards)), "Wrong precision")
    # The archive also has a duplicate agreement view for inspection.
    waiting = record["waiting"][index] > 0
    np.testing.assert_array_equal(record["agreement_sum"][index],
                                  guards[0] if waiting else np.zeros_like(guards[0]), strict=True)
    counted = dict(values=values.nbytes, moments=moments.nbytes, centers=centers.nbytes,
                   guard=sum(x.nbytes for x in guards))
    total = sum(counted.values())
    require(total <= 634624, "Exceeded array budget")
    return dict(**counted, arrays=total, working_and_pending=6*values[0].nbytes,
                key_metadata=sum(record[k][index, used].nbytes for k in ("counts", "high", "mapping")),
                clocks_and_residents=2*clocks.nbytes, shared=2683392*4)


def access(prior, record, logs, rates):
    w = record["writes"]
    incoming = H.ledger(prior, IDLE)["status"] == H.LIVE
    ledger = H.ledger(np.r_[prior, w], IDLE)["status"]
    status = ledger[len(prior):]
    stored = status == H.STORED
    # Attribute weight and key contributions by source tick, not confirmation time.
    mixed = np.arange(len(w)) < 31
    boundary = (np.arange(len(w)) % 500 < 31) & ~mixed
    accepted = record["chosen"] != Q.REFUSE
    unsafe = (w != 4) | mixed
    added = record["incorporated"]
    inherited = H.counts(ledger[:len(prior)][incoming])
    additions = int(record["counts"][-1].sum()-record["counts"][0].sum())
    require(additions == int(added.sum())+inherited["committed"], "Lost inherited key contributions")

    def first(mask):
        ix = np.flatnonzero(mask)
        return int(ix[0])+1 if len(ix) else None

    def counts(selected):
        return dict(total=int(selected.sum()), refused=int((selected & ~accepted).sum()),
                    writes=np.bincount(w[selected], minlength=6).tolist(),
                    retained=np.bincount(w[stored & selected], minlength=5).tolist(),
                    added=int((added & selected).sum()), unsafe=int((selected & stored & unsafe).sum()),
                    unsafe_keys=int((selected & added & unsafe).sum()), **H.counts(status[selected]))

    overall = counts(np.ones(len(w), bool))
    first_promotion = first(record["promoted"] & (w == 4))
    cross_board = np.flatnonzero(boundary & stored)
    runs = [dict(first=int(ix[0])+1, last=int(ix[-1])+1) for ix in
            np.split(cross_board, np.flatnonzero(np.diff(cross_board) > 1)+1) if len(ix)]
    return dict(total=overall, pure=counts(~mixed), mixed=counts(mixed), board_changes=counts(boundary),
                retained_board_runs=runs,
                inherited=inherited, inherited_added=additions-int(added.sum()),
                first_write=first(w < IDLE), first_new_write=first(w == 4),
                first_confirmation=first_promotion, first_cold=first(logs["cold"]),
                first_eviction=first(logs["evicted"] < IDLE), reduced=int(rates.sum()),
                confirmed=bool(overall["retained"][4]),
                safe=not (overall["unsafe"] or overall["unsafe_keys"]))


def grade(row):
    pct = row["Key"]["pct"]
    paddle = J.rate(row["Key"], "paddle")
    failed = Y.floors(pct)
    for k, threshold in (("DF", 60), ("DG", 60), ("FG", 60), ("G", 80)):
        if pct[k] < threshold:
            failed.append(k)
    if paddle < 70:
        failed.append("paddle")
    return dict(paddle=paddle, ball=J.rate(row["Key"], "ball"), passed=not failed, failed=failed)


def readings(folder, journey, prior, record, saved, views, truth, copied, points):
    rows, permanent = {}, {}
    for i, t in enumerate(TICKS):
        n = len(saved[0][t][0])
        route = {w:record[w+"_route"][i] for w in WORLDS}
        require(all(((v < n) | (v == IDLE)).all() for v in route.values()), "Read from empty slot")
        keys = {w:np.where(v == IDLE, n, v) for w, v in route.items()}
        s, initial = (record["sums"][k, :5].astype(float) for k in (i, 0))
        drift = (1-(s*initial).sum(1)/(np.linalg.norm(s, axis=1)*np.linalg.norm(initial, axis=1))).tolist()
        writes = record["writes"][:t]
        ledger = H.ledger(np.r_[prior, writes], IDLE)
        for b, (prefix, table) in enumerate((("", rows), ("permanent_", permanent))):
            state = saved[b][t]
            row = table[str(t)] = scores(views[folder.name, b, t], keys, truth, copied)
            require(row == json.loads((folder/f"{prefix}score_{t}.json").read_text()), "Bad forecast score")
            if not t:
                old = json.loads((journey/"Journey"/f"{prefix}score_{START}.json").read_text())
                for name, entry in old.items():
                    for k, v in entry.items():
                        if isinstance(v, dict):
                            require(all(row[name][k][x] == item for x, item in v.items()), "Old open result changed")
                        else:
                            require(row[name][k] == v, "Old count changed")
            row.update(grade(row))
            reference = saved[b][0][0]
            if n == 5:
                reference = np.vstack((reference, saved[1][0][0][int(record["parent"])]))
            row.update(A.changes(state, (reference,)))
            row.update(H.counts(ledger["status"][len(prior):]), key_drift=drift,
                       resident=points[t]["resident" if b else "visible"].tolist(),
                       active=ledger["active"], run=ledger["run"], storage=budget(state, record, i),
                       writes=np.bincount(writes, minlength=6).tolist())
    return dict(rows=rows, permanent=permanent)


def decision(report):
    failed = {b:[t for t in TICKS if t >= 3000 and not report[b][str(t)]["passed"]]
              for b in ("rows", "permanent")}
    accuracy = not any(failed.values())
    return dict(failed=failed["rows"], permanent_failed=failed["permanent"], accuracy=accuracy,
                advance=accuracy and report["confirmed"] and report["safe"])


def audit(out, vision, discs, parent, cal, journey, workers, replay):
    require(workers > 0, "Need CPU workers")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    old, prior, opening, hashes = inherit(journey, ids)
    successor = rule()
    frames = recording(out, journey, successor)
    movie = frames[:LENGTH+31]
    watched, targets = U.court_questions()
    overlap = U.duplicates(movie, questions(watched, successor))
    require(not any(overlap.values()), "Repeated open histories")
    clips, loss = observations(out, model, frames, workers)
    limits = E.training(discs)
    require(limits == json.loads((cal/"bounds.json").read_text()), "Different threshold")
    flags = loss.sum(1) > limits["thresholds"]["Maximum"]
    cases = E.archived(parent/"keys.npz", E.KEYS)
    keys = {w:cases[w] for w in ("A", "D", "Discs")}
    for w, name in (("F", "nearby_keys.npy"), ("E", "letter_keys.npy"), ("Breakout", "breakout_keys.npy")):
        require(A.digest(journey/name) == D.SHA[name], "Changed prior query file")
        keys[w] = np.load(journey/name)
    histories = {}
    truth = {k:y[0].reshape(896, 16) for k, y in W.targets().items()}
    histories["E"], truth["E"] = L.questions(L.substitution())
    histories["F"], truth["F"] = N.questions(N.rule())
    histories["G"], truth["G"] = N.questions(successor)
    keys["G"] = np.load(out/"seventh_keys.npy")
    with torch.inference_mode():
        N.S.verify_keys(model, N.G.pixels(histories["G"]), keys["G"])
    print("Matched recording, inputs, open histories and seven read sets", flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
    records, points, saved, reports, costs, devices = {}, {}, {}, {}, {}, {}
    for arm in ARMS:
        folder = out/arm
        record, tests = route(A.features(clips, LENGTH), flags, old, arm == "Trade")
        records[arm] = record
        D.lookup(record, keys)
        K.selection(folder/"selection.npz", record)
        ix = np.flatnonzero(record["split"])
        event = int(ix[0])+1 if len(ix) else None
        costs[arm], devices[arm] = trace(folder, source, record, movie)
        logs, rates, points[arm], joined, values = events(folder, prior, hashes, record, event)
        saved[arm] = snapshots(folder, ids, opening, prior, record, event, points[arm], joined, values)
        reports[arm] = dict(split=event, parent=int(record["parent"]), tests=tests,
                            **access(prior, record, logs, rates))
        print(arm, "Verified decisions, rates, confirmations and states. Split", event, flush=True)
        if replay:
            steps = replay_all(codec, net, base, ids, prior, opening, movie, record, event, costs[arm],
                               saved[arm], logs, rates, points[arm], joined, values)
            print("Independently replayed", steps, arm, "optimizer steps", flush=True)
    stop = (reports["Trade"]["split"] or LENGTH+1)-1
    for k in ("writes", "chosen", "threshold", "similarity", "promoted", "rescued"):
        np.testing.assert_array_equal(records["Full"][k][:stop], records["Trade"][k][:stop], strict=True)
    np.testing.assert_array_equal(costs["Full"][:stop], costs["Trade"][:stop], strict=True)
    for t in TICKS:
        if t <= stop:
            for b in range(3):
                T.equal_state(saved["Full"][b][t], saved["Trade"][b][t])
    court = watched[:, :24].copy()
    copied = Q.court_counts(J.detect(court[:, -1].copy(), targets, {}))
    views = forecasts(out, journey, saved, model, base, ids, histories, court, targets, workers)
    for arm in ARMS:
        report = reports[arm]
        report.update(readings(out/arm, journey, prior, records[arm], saved[arm], views, truth, copied, points[arm]))
        report.update(decision(report))
    def gain(k):
        return (reports["Trade"][k][str(LENGTH)]["Key"]["pct"]["DG"]
                - reports["Full"][k][str(LENGTH)]["Key"]["pct"]["DG"])
    live, permanent = gain("rows"), gain("permanent")
    advance = reports["Trade"]["advance"] and min(live, permanent) >= 10
    print("D+G gain", live, permanent, "advance", advance, flush=True)
    archive(out/"summary.json", dict(arms=reports, devices=devices, overlap=overlap, matched=stop,
                                     gain=live, permanent_gain=permanent, advance=advance, end=LENGTH), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "parent", "cal", "journey"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    audit(**vars(parser.parse_args()))
