"""Task 00379. Independent audit of optimizer retention over seven-world returns."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
import torch

import cadence_tape as tapes
import interleave_check as I
import seventh_check as S
from folio_check import require
from folio_eval import archive
from sevenback_inputs import ARMS, LENGTH, TICKS, WORLDS
from seventh_check import (A, D, E, F, H, J, K, L, M, N, P, Q, R, T, U, V, W, X, IDLE)

SEED, REPLAY = 379, 6000
DURATIONS = (64, 96, 128, 160, 192, 256, 384, 512, 768, 1024, 1280, 1993)
SLOT = np.array([5, 5, 1, 2, 0, 3, 4])
KEY = np.array([0, 0, 2, 3, 1, 4, 5])
LIVE = "e1bbb3fec50662eb0452cdf4c31192c995ad96d78d379310a64b822aeede44ac"
PRIOR = {
    "selection.npz":"b9fdc6cc6b52b5c889c76a299469ff721ad9830dbb0d4b6383afa075e461e598",
    "training.npz":"6ca7c0ab282c4b4ab17fa0de0c30039c02d73e00b8ba0bc6f1ed792ab5951c8a",
    "6000.npz":LIVE,
    "slow_6000.npz":"7c089b26be72794813dc37b980de13da6ac174316880e5f68fb9cbb390565c5e",
    "pending_6000.npz":"b288a30e7161b030e4bea346c94f144c16efe53ff81dc97b3ee264d27bb72b8b",
    "blocks.npz":"0aa95d7de782762b61292cf4c4935997a47b291a798949e80b00ea12238729f8",
    "events.npz":"9cf210fc35915aaddb832e7d73ec49dfa4f364b4a795ffb7d1fb1bed509582df",
    "cold_rate.npy":"1e675449885c9484c590804d342778839355591cd88d5ee481889cc85b449963",
    "score_6000.json":"c561187441e161384874029e90c66d410b160c092db6b79bc6a11cec3e99cc2f",
    "permanent_score_6000.json":"e58dda2d54d57d94ec456ea89526eafecec23fb713aedea13ad288bd582de43b",
}
FRAMES = "637866e8c51496b47402d01468c327949a5e500c88899f1b6a3fd50b1ff596fb"


def inherit(seventh, ids):
    folder = seventh/"Trade"
    for name, digest in PRIOR.items():
        require(A.digest(folder/name) == digest, "Changed source "+name)
    with np.load(folder/"selection.npz") as f, np.load(folder/"training.npz") as trace:
        old = dict(f)
        prior = trace["chosen"]
        np.testing.assert_array_equal(old["writes"], prior, strict=True)
    at = H.ledger(prior, IDLE)
    opening = []
    for name in ("6000.npz", "slow_6000.npz"):
        with np.load(folder/name) as data:
            np.testing.assert_array_equal(data["indices"], ids, strict=True)
            np.testing.assert_array_equal(data["resident"], [4])
            opening.append(tuple(data[k] for k in ("values", "moments", "steps")))
    with np.load(folder/"pending_6000.npz") as data:
        require(data["active"] == at["active"] == 4 and data["run"] == at["run"] == 441
                and not data["cold_rate"], "Wrong active continuation")
        opening.append(tuple(data[k] for k in ("values", "moments", "step")))
    with np.load(folder/"blocks.npz") as data:
        hashes = dict(zip(data["tick"].tolist(), data["sha256"], strict=True))
    np.testing.assert_array_equal(H.digest(*D.row(opening[1], 4, [4])), hashes[at["confirmed"][4]])
    np.testing.assert_array_equal(H.digest(*opening[2]), hashes[at["pending"]])
    require(not np.load(folder/"cold_rate.npy")[-1] and old["age"][-1] == 441 and
            old["chosen"][-1] == 5 and old["ticks"][-1] == 6000, "Lost prior G run")
    return old, prior, opening, hashes


def schedule():
    rng = np.random.default_rng(SEED)
    edges = [iter(rng.permutation(np.repeat(np.delete(np.arange(7), j), 2))[::-1]) for j in range(7)]
    trail = []

    def walk(u):
        for v in edges[u]:
            walk(int(v))
        trail.append(u)

    walk(6)
    vertices = np.array(trail[::-1], np.uint8)
    order = vertices[1:]
    matrix = np.bincount(7*vertices[:-1]+order, minlength=49).reshape(7, 7)
    np.testing.assert_array_equal(matrix, 2*(1-np.eye(7, dtype=int)))
    require(vertices[0] == order[-1] == 6, "Not a G-to-G circuit")
    lengths = np.empty(84, np.int64)
    for w in range(7):
        sizes = list(DURATIONS)
        sizes[-1] += int(w == 6)
        lengths[order == w] = np.random.default_rng([SEED, w, 2]).permutation(sizes)
    labels = np.repeat(order, lengths)
    np.testing.assert_array_equal(np.bincount(labels), [6857]*6+[6858])
    ends = np.cumsum(lengths)
    extra = (ends-lengths+384)[lengths > 384]
    ticks = np.unique(np.r_[0, 500, 3000, 6000, 12000, np.arange(24000, 48001, 4000), ends, extra])
    np.testing.assert_array_equal(np.asarray(TICKS), ticks)
    return order, lengths, labels


def recording(out, seventh):
    order, lengths, labels = schedule()
    require(A.digest(seventh/"frames.npy") == FRAMES, "Different previous recording")
    movie = np.load(out/"frames.npy", mmap_mode="r")
    require(movie.shape == (LENGTH+31, 64, 64) and movie.dtype == np.uint8, "Wrong movie")
    original = np.load(seventh/"frames.npy", mmap_mode="r")
    np.testing.assert_array_equal(movie[:31], original[6000:6031], strict=True)
    initial = np.stack([np.random.default_rng([SEED, j, 0]).permutation(16)
                        for j in range(60)]).astype(np.uint8)
    phase = np.array([np.random.default_rng([SEED, j, 1]).integers(7) for j in range(60)], np.uint8)
    for k, w in enumerate((0, 2, 3, 5, 6)):
        arc = []
        for j, count in enumerate(lengths[order == w]):
            i = 5*j+k
            if k < 2:
                cycle = N.X.pages(WORLDS[w], initial[i])
            else:
                cycle = L.orbit(initial[i], (L.substitution(), N.rule(), S.rule())[k-2])
            arc.append(N.G.pixels(cycle)[((phase[i]+np.arange(count))//7) % 16])
        np.testing.assert_array_equal(movie[31:][labels == w], np.concatenate(arc), strict=True)
    success = np.zeros(LENGTH, bool)
    for w, name in ((1, "discs"), (4, "court")):
        cfg = tapes.make_config(tapes.environments()[name], auto_reset=True)
        world = tapes.make_world(1, cfg, seed=SEED)
        expected = np.empty((int((labels == w).sum()), 64, 64), np.uint8)
        expected[0] = world.observe()["image"][0, ..., 0]
        won = np.zeros(len(expected), bool)
        for i in range(1, len(expected)):
            obs, _, _, info = world.step(np.zeros((1, 3)))
            expected[i] = obs["image"][0, ..., 0]
            if w == 4:
                won[i] = info["success"][0]
        np.testing.assert_array_equal(movie[31:][labels == w], expected, strict=True)
        success[labels == w] = won
    with np.load(out/"stream.npz") as f:
        expected = dict(labels=labels, order=order, lengths=lengths, boards=initial, phase=phase, success=success)
        require(set(f) == set(expected), "Unexpected stream fields")
        for k, v in expected.items():
            np.testing.assert_array_equal(f[k], v, strict=True, err_msg=k)
    return movie, labels, lengths


def route(features, flags, old, ticks=TICKS, *, first_block=32):
    """Decide before incorporating the just-confirmed block into the readout."""
    n = len(flags)
    s, c, h, m = (old[k][-1].copy() for k in D.FIELDS)
    history = np.r_[old["chosen"][-31:], np.full(n, Q.REFUSE, np.uint8)]
    writes = np.full(n, IDLE, np.uint8)
    promoted, added, rescued = np.zeros((3, n), bool)
    score, threshold = np.empty((2, n), np.float64)
    work, pending = (old[k][-1].copy() for k in ("work", "pending"))
    age, count, last = (int(old[k][-1]) for k in ("age", "flags", "pending_flags"))
    previous = int(old["writes"][-1])
    first = 32  # The inherited writer always finishes under its old rule.

    def snapshot():
        return dict(sums=s.copy(), counts=c.copy(), high=h.copy(), mapping=m.copy(), age=age,
                    work=work.copy(), pending=pending.copy(), flags=count, pending_flags=last,
                    agreement_sum=np.zeros_like(work), waiting=0)

    saved = [snapshot()]
    for i, (x, flag) in enumerate(zip(features, flags, strict=True)):
        j, score[i], threshold[i], rescued[i] = X.admit(x, flag, s, c, h, history[i+30])
        history[i+31] = j
        if j != Q.REFUSE and (history[i:i+32] == j).all():
            writes[i] = m[j]
        if writes[i] != previous:
            first = first_block
            work.fill(0)
            pending.fill(0)
            age = count = last = 0
        previous = writes[i]
        if previous < IDLE:
            age += 1
            work += x
            count += int(flag)
            if age >= first and (age-first) % 32 == 0:
                if age > first:
                    width = first if age == first+32 else 32
                    s[j] += pending
                    c[j] += width
                    h[j] += last
                    promoted[i] = True
                    added[max(0, i-31-width):max(0, i-31)] = True
                pending = work
                work = np.zeros_like(pending)
                last, count = count, 0
        if i+1 in ticks:
            saved.append(snapshot())
    fields = {k:np.stack([snap[k] for snap in saved]) for k in saved[0]}
    fields.update({k:np.zeros(n, bool) for k in ("requests", "held", "split", "cede", "rejected")})
    return dict(**fields, ticks=np.asarray(ticks, np.int64), parent=np.int64(-1), chosen=history[31:],
                writes=writes, similarity=score, threshold=threshold, rescued=rescued, promoted=promoted,
                incorporated=added, agreement=np.full(n, -1.), required=np.full(n, -1.))


def trace(folder, source, record, movie, *, first_block=32):
    expected = dict(arm=folder.name, source=source, source_arm="Trade", seed=SEED, block=32,
                    resume_sha256=LIVE, saves=list(TICKS), private=15808, shared=2683392,
                    lr=A.LR, cold_lr=M.COLD)
    if first_block != 32:
        expected["first_block"] = first_block
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"device", "torch", "cuda"} and
            all(info[k] == v for k, v in expected.items()), "Incorrect settings")
    w = record["writes"]
    K.selection(folder/"selection.npz", record)
    with np.load(folder/"training.npz") as data:
        require(set(data) == {"chosen", "losses", "sha256"}, "Invalid training fields")
        np.testing.assert_array_equal(data["chosen"], w, strict=True)
        raw = np.frombuffer(hashlib.sha256(movie).digest(), np.uint8)
        np.testing.assert_array_equal(data["sha256"], raw, strict=True)
        loss = data["losses"]
    require(loss.shape == (len(w), 2) and loss.dtype == np.float32 and np.isfinite(loss).all()
            and (loss[w == IDLE] == -1).all() and (loss[w < IDLE] >= 0).all(), "Invalid update evidence")
    return loss, info["device"]


def timeline(writes, capacity, ticks=TICKS, *, first_block=32):
    """Use ordered Python mappings for retained clocks. Cold status lasts the whole run."""
    active, age, clock, reduced = 4, 441, 5049, False
    first = 32
    retained = {4:4992}
    cold, rates = np.zeros((2, len(writes)), bool)
    evicted = np.full(len(writes), IDLE, np.uint8)
    owners = np.full((len(writes), IDLE), IDLE, np.uint8)
    checkpoints = {}

    def save(t):
        resident = list(retained)
        steps = np.array([retained.get(j, 0) for j in range(IDLE)], np.int64)
        visible, live = resident.copy(), steps.copy()
        if active < IDLE:
            live[active] = clock
            if active not in visible:
                visible[0] = active
        checkpoints[t] = dict(resident=np.array(resident, np.int64), visible=np.array(visible, np.int64),
                              slow=steps, live=live, active=active, run=age, cold_rate=reduced)

    save(0)
    for i, j in enumerate(map(int, writes)):
        if active != j:
            first = first_block
            active, age = j, 0
            cold[i] = reduced = j != IDLE and j not in retained
            clock = retained.get(j, 0)
        if j < IDLE:
            rates[i] = reduced
            clock += 1
            age += 1
            if age >= first+32 and (age-first) % 32 == 0:
                retained.pop(j, None)
                if len(retained) == capacity:
                    evicted[i] = next(iter(retained))
                    del retained[evicted[i]]
                retained[j] = clock-32
        owners[i, :len(retained)] = list(retained)
        if i+1 in ticks:
            save(i+1)
    return dict(cold=cold, evicted=evicted, residents=owners), rates, checkpoints


def events(folder, prior, old_hashes, record, *, capacity=None, first_block=32, ledger_fn=H.ledger):
    writes = record["writes"]
    if capacity is None:
        capacity = 1 if folder.name == "One" else 5
    logs, rates, points = timeline(writes, capacity, first_block=first_block)
    with np.load(folder/"events.npz") as data:
        require(set(data) == set(logs), "Wrong event fields")
        for k in logs:
            np.testing.assert_array_equal(logs[k], data[k], strict=True, err_msg=k)
    np.testing.assert_array_equal(rates, np.load(folder/"cold_rate.npy"), strict=True)
    n = len(prior)
    plan = ledger_fn(np.r_[prior, writes], IDLE)
    mask = plan["tick"] > n
    times = plan["tick"][mask]
    with np.load(folder/"blocks.npz") as data:
        require(set(data) == {"tick", "slot", "sha256", "values_sha256"}, "Wrong snapshot fields")
        np.testing.assert_array_equal(data["tick"], times-n, strict=True)
        np.testing.assert_array_equal(data["slot"], plan["slot"][mask], strict=True)
        for k in ("sha256", "values_sha256"):
            require(data[k].shape == (len(times), 32) and data[k].dtype == np.uint8, "Wrong hashes")
        hashes = old_hashes | dict(zip(times.tolist(), data["sha256"], strict=True))
        values = dict(zip(times.tolist(), data["values_sha256"], strict=True))
    return logs, rates, points, hashes, values


def snapshots(folder, ids, opening, prior, record, points, hashes, values, *, ledger_fn=H.ledger):
    joined = np.r_[prior, record["writes"]]
    n = len(prior)
    root = H.ledger(prior, IDLE)
    live, slow, queued = {}, {}, {}
    for t in TICKS:
        plan = ledger_fn(joined[:n+t], IDLE)
        point = points[t]
        require((point["active"], point["run"]) == (plan["active"], plan["run"]), "Wrong active run")
        resident, visible = point["resident"], point["visible"]
        slow[t] = D.state(folder/f"slow_{t}.npz", ids, resident, point["slow"])
        live[t] = D.state(folder/f"{t}.npz", ids, visible, point["live"])
        queued[t] = S.pending(folder/f"pending_{t}.npz", len(ids), point, plan["pending"], hashes,
                              block=plan.get("pending_width", 32))
        for j, when in enumerate(plan["confirmed"]):
            if when in values:
                R.verify_value(slow[t][0][j], values[when])
            elif when == root["pending"]:
                np.testing.assert_array_equal(slow[t][0][j], opening[2][0], strict=True)
            else:
                require(when == root["confirmed"][j], "Unknown inherited confirmation")
                np.testing.assert_array_equal(slow[t][0][j], opening[1][0][j], strict=True)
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


def replay(codec, net, base, ids, prior, opening, movie, writes, loss,
           saved, logs, rates, points, hashes, values, *, ledger_fn=H.ledger):
    """Independent conventional AdamW on every accepted example through the first 6k."""
    n, joined = len(prior), np.r_[prior, writes[:REPLAY]]
    root = H.ledger(prior, IDLE)
    trajectory = {root["pending"]:opening[2]}

    def state(j, when, cold=False):
        if when in trajectory:
            current = trajectory[when]
        else:
            require(when == root["confirmed"][j], "Unknown recalled optimizer source")
            current = D.row(opening[1], j, [4]) if j == 4 else (opening[1][0][j], None, None)
        if cold:
            return current[0], np.zeros((2, len(ids)), np.float32), np.int64(0)
        require(current[1] is not None, "Missing moments on a warm activation")
        return current

    count = 0
    for a, b, j in H.spans(writes[:REPLAY], IDLE):
        if not a and j == root["active"]:
            start = D.row(opening[0], j, [4])
        else:
            when = ledger_fn(joined[:n+a], IDLE)["confirmed"][j]
            start = state(j, when, logs["cold"][a])
        require((rates[a:b] == rates[a]).all(), "Rate changed within a run")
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
    require(count == int((writes[:REPLAY] < IDLE).sum()), "Incomplete optimizer replay")
    for t in TICKS:
        if not 0 < t <= REPLAY:
            continue
        plan = ledger_fn(joined[:n+t], IDLE)
        for branch, field in enumerate(("visible", "resident")):
            residents = points[t][field]
            for j in residents:
                expected = (trajectory[n+t] if branch == 0 and j == plan["active"]
                            else state(j, plan["confirmed"][j]))
                T.equal_state(D.row(saved[branch][t], j, residents), expected)
        if plan["pending"] is not None:
            T.equal_state(saved[2][t], trajectory[plan["pending"]])
    return count


def matched(writes, costs, rates, saved):
    """The first differing rate acts only after that tick's prediction is observed."""
    ix = np.flatnonzero(rates["One"] != rates["Keep"])
    same = int(ix[0]) if len(ix) else len(writes)
    require(same == len(writes) or writes[same] < IDLE, "Rate changed on an idle tick")
    np.testing.assert_array_equal(costs["One"][:same+1], costs["Keep"][:same+1], strict=True)
    for t in TICKS:
        if t > same:
            break
        for index in (0, 1):
            np.testing.assert_array_equal(saved["One"][index][t][0], saved["Keep"][index][t][0],
                                          strict=True, err_msg=f"Weights diverged before {t}")
    return same


def budget(state, record, index):
    values, moments, clocks = state
    require(len(values) == 5 and 1 <= len(clocks) == len(moments) <= 5 and
            (record["counts"][index] > 0).all(), "Wrong bank size")
    centers = record["sums"][index]
    guards = [record[k][index] for k in ("work", "pending")]
    require(all(x.dtype == np.float32 for x in (values, moments, centers, *guards)),
            "Wrong storage precision")
    size = values.nbytes + moments.nbytes + centers.nbytes + sum(x.nbytes for x in guards)
    require(size == 573696+126464*(len(clocks)-1), "Incorrect persistent footprint")
    return int(size)


def unpack(data, name, anchor, base):
    """Each residual is an unsigned byte offset from the same world's opening images."""
    if name == anchor:
        require(set(data) == {"pixels", "sample"}, "Invalid opening archive")
        return data["pixels"]
    require(set(data) == {"base", "delta", "sample"} and data["base"].shape == ()
            and data["base"].dtype.kind == "U" and data["base"].item() == anchor, "Wrong delta base")
    change = data["delta"]
    require(change.dtype == np.uint8 and change.shape == base.shape, "Invalid delta")
    return np.add(base, change, dtype=np.uint8)


def inventory(states, record, frozen):
    """Derive exactly the selected world and predictor pairs from the verified states."""
    views, private, anchors, prior = {}, {}, {}, set()
    for arm in states:
        for b in (0, 1):
            for i, t in enumerate(TICKS):
                names = []
                for j, x in enumerate((*states[arm][b][t][0], frozen)):
                    digest = hashlib.sha256(x.tobytes()).hexdigest()
                    names.append(digest)
                    for w in WORLDS:
                        if (record[w+"_route"][i] == j).any():
                            private[w, digest] = x
                            if not t:
                                anchors.setdefault(w, digest)
                                prior.add((w, digest))
                views[arm, b, t] = names
    return views, private, anchors, prior


def forecasts(out, seventh, states, record, model, base, ids, histories, court, targets, workers):
    """Decode all rows and independently reconstruct a stratified CPU sample per predictor."""
    inputs = L.probes(model, histories["E"])
    inputs["Breakout"] = J.probes(model, court)["Breakout"]
    with torch.inference_mode():
        index = inputs["E"][0]
        for w in ("F", "G"):
            frames = torch.from_numpy(N.G.pixels(histories[w][index]))
            inputs[w] = (index, None, None, None, model.codes(frames))
    views, private, anchors, prior = inventory(states, record, base["weights"].numpy()[ids])
    directory = out/"forecasts"
    require({p.stem for p in directory.glob("*.npz")} == {f"{w}_{token}" for w, token in private},
            "Wrong forecast inventory")
    initial = {}
    for w, token in anchors.items():
        with np.load(directory/f"{w}_{token}.npz") as data:
            initial[w] = data["pixels"]
    cache = threading.local()

    @torch.inference_mode()
    def check(pair):
        w, token = pair
        if not hasattr(cache, "model"):
            cache.model = copy.deepcopy(model)
        local = cache.model
        with np.load(directory/f"{w}_{token}.npz") as data:
            pixels = unpack(data, token, anchors[w], initial[w])
            sample = data["sample"]
        motion = w in ("Breakout", "Discs")
        n, rows, horizon = (1024, [0], 7) if motion else (896, [0, 384], 6)
        require(pixels.shape == (n, 64, 64) and sample.shape == (len(rows), 8, 64, 64)
                and pixels.dtype == sample.dtype == np.uint8, "Invalid forecast layout")
        np.testing.assert_array_equal(pixels[rows], sample[:, horizon], strict=True)
        if pair in prior:
            with np.load(seventh/"forecasts"/f"{token}.npz") as previous:
                for kind, arr in (("pixels", pixels), ("sample", sample)):
                    np.testing.assert_array_equal(arr, previous[w+"_"+kind], strict=True)
        weights = base["weights"].index_copy(0, torch.from_numpy(ids), torch.from_numpy(private[pair]))
        torch.nn.utils.vector_to_parameters(weights, local.predictor.parameters())
        ix, codes = inputs[w][0], inputs[w][-1]
        rendered = local.paint(codes[:, -1:]+local.predictor.ahead_block(codes))
        require(torch.isfinite(rendered).all(), "Invalid CPU forecast")
        expected = (rendered*255).round().clamp(0, 255).byte().numpy()
        at = np.searchsorted(ix, rows)
        np.testing.assert_array_equal(ix[at], rows)
        error = 0.
        for a, b in ((expected[:, horizon], pixels[ix]), (expected[at], sample)):
            error = max(error, float(np.sqrt(np.square(a.astype(np.float32)-b).mean((-2, -1))).max()))
        require(error < 1., f"CPU frame error for {w} {token} was {error}")
        if w == "Breakout":
            answer = J.detect(pixels, targets, {})
        elif w == "Discs":
            counts = W.decode(w, pixels, {})
            require(all((counts[k][:, 0] == 2).all() for k in ("food", "poison")), "Wrong targets")
            answer = np.stack([counts[k][:, 1] for k in ("food", "poison")], axis=1)
        else:
            answer = W.decode(w, pixels, {})[0]
        return answer, error

    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        results = dict(zip(private, pool.map(check, private), strict=True))
    audit = dict(forecasts=len(results), maximum_rmse=max(error for _, error in results.values()),
                 counts={w:sum(v == w for v, _ in private) for w in WORLDS})
    return views, {k:a for k, (a, _) in results.items()}, audit


def scores(decoded, tokens, routes, truth):
    selected = {}
    for w, ix in routes.items():
        rows = np.unique(ix)
        first = decoded[w, tokens[rows[0]]]
        chosen = np.empty_like(first)
        for j in rows:
            chosen[ix == j] = decoded[w, tokens[j]][ix == j]
        selected[w] = chosen
    hit = {w:selected[w] == target for w, target in truth.items()}
    ad = truth["A"] != truth["D"]
    require(int(ad.sum()) == 13349 and np.all(truth["D"] != truth["E"]), "Bad familiar tests")
    numbers, pct = S.joint(selected, truth)
    df, numbers["DF"] = N.joint(selected["D"], selected["F"], truth)
    pct.update(df)
    for w in ("A", "D", "E"):
        pct[w] = 100*int(hit[w].sum())/14336
    both = int((hit["D"] & hit["E"]).sum())
    food, poison = selected["Discs"].sum(0)
    pct.update(joint=100*int((hit["A"][ad] & hit["D"][ad]).sum())/13349,
               DE=100*both/14336, Discs=100*int(food)/2048, poison=100*int(poison)/2048)
    choices = {w:np.bincount(ix, minlength=6).tolist() for w, ix in routes.items()}
    return dict(Key=dict(pct=pct, choice=choices, **numbers, both=both, D=int(hit["D"].sum()),
                         E=int(hit["E"].sum()), **Q.court_counts(selected["Breakout"]),
                         replacement=int((selected["D"] == truth["E"]).sum()),
                         reverse=int((selected["E"] == truth["D"]).sum())))


def coverage(prior, record, labels, logs, rates, *, first_block=32, ledger_fn=H.ledger):
    """Assign each update and key addition to its source, including the inherited overlap."""
    w, chosen = record["writes"], record["chosen"]
    ledger = ledger_fn(np.r_[prior, w], IDLE)
    before = H.ledger(prior, IDLE)
    inherited = H.counts(ledger["status"][:len(prior)][before["status"] == H.LIVE])
    status = ledger["status"][len(prior):]
    positions = np.arange(len(w))
    starts = np.r_[0, 1+np.flatnonzero(np.diff(labels))]
    pure = positions-np.maximum.accumulate(np.where(np.isin(positions, starts), positions, 0)) >= 31
    stored, wrote = status == H.STORED, w < IDLE
    raw, added = chosen != Q.REFUSE, record["incorporated"]
    wrong = wrote & (w != SLOT[labels])
    alien = raw & (chosen != KEY[labels])
    np.testing.assert_array_equal(stored, added, strict=True)
    count = np.bincount(chosen[added], minlength=6)
    count[5] += inherited["committed"]
    np.testing.assert_array_equal(count, record["counts"][-1]-record["counts"][0])
    interrupted = np.zeros(len(w), bool)
    waiting = np.zeros(len(w), bool)
    for a, b, _ in H.spans(w, IDLE):
        if logs["cold"][a] and b-a < first_block+32:
            (waiting if b == len(w) else interrupted)[a] = True

    def counts(mask):
        def total(ix):
            return int((mask & ix).sum())
        return dict(total=int(mask.sum()), refused=total(~raw), accepted=total(raw),
                    wrong_key=total(alien), added=total(added), wrong_added=total(alien & added),
                    writes=total(wrote), wrong_write=total(wrong), wrong_committed=total(wrong & stored),
                    correct_committed=total(stored & ~wrong), cold=total(logs["cold"]),
                    failed_cold=total(interrupted), pending_cold=total(waiting),
                    reduced=total(rates), evictions=total(logs["evicted"] < IDLE), **H.counts(status[mask]))

    by_world = {w:counts(pure & (labels == i)) for i, w in enumerate(WORLDS)}
    visits = []
    for a, b in zip(starts, np.r_[starts[1:], len(w)], strict=True):
        visit = (positions >= a) & (positions < b)
        mask = visit & pure & wrote & ~wrong
        correct = np.flatnonzero(mask)
        # Only count a commitment of new, correctly addressed work from this visit.
        if "when" in ledger:
            due = ledger["when"][len(prior):][mask] - len(prior)
            due = due[(due > a) & (due <= b)]
            first = int(due.min()-a) if len(due) else None
        else:
            confirmations = np.flatnonzero(visit & record["promoted"] & mask)
            first = next((int(t+1-a) for t in confirmations if mask[max(0, t-63):max(0, t-31)].any()), None)
        visits.append(dict(start=int(a), end=int(b), length=int(b-a), world=WORLDS[labels[a]],
                           first_write=int(correct[0]+1-a) if len(correct) else None,
                           first_confirmation=first, pure=counts(visit & pure), mixed=counts(visit & ~pure)))
    by_length = {}
    for n in sorted({v["length"] for v in visits}):
        group = [v for v in visits if v["length"] == n and v["world"] not in ("A", "Discs")]
        by_length[str(n)] = dict(visits=len(group), missed=sum(v["pure"]["correct_committed"] == 0
                                                              for v in group))
    safe = not (stored & (~pure | wrong)).any() and not (added & (~pure | alien)).any()
    access = all(by_world[w]["correct_committed"] > 0 for w in WORLDS if w not in ("A", "Discs"))
    return dict(coverage=by_world, visits=visits, by_length=by_length, inherited_tail=inherited,
                safe=safe, access=access, total=counts(np.ones(len(w), bool)), pure=counts(pure),
                mixed=counts(~pure), cold_by_slot=np.bincount(w[logs["cold"]], minlength=5).tolist(),
                interrupted_ticks=(np.flatnonzero(interrupted)+1).tolist())


def readings(folder, seventh, record, prior, saved, points, logs, rates, views, decoded, truth, *,
             ledger_fn=H.ledger):
    rows, permanent = {}, {}
    for i, t in enumerate(TICKS):
        routes = {w:record[w+"_route"][i] for w in WORLDS}
        writes = record["writes"][:t]
        ledger = ledger_fn(np.r_[prior, writes], IDLE)
        for b, (prefix, table) in enumerate((("", rows), ("permanent_", permanent))):
            names = views[folder.name, b, t]
            row = table[str(t)] = scores(decoded, names, routes, truth)
            require(row == json.loads((folder/f"{prefix}score_{t}.json").read_text()),
                    f"Incorrect {folder.name}/{prefix}score_{t}")
            if not t:
                old = json.loads((seventh/"Trade"/f"{prefix}score_6000.json").read_text())
                require(row["Key"] == old["Key"], "Different initial scores")
            row.update(S.grade(row))
            row.update(A.changes(saved[b][t], saved[b][0]))
            row.update(H.counts(ledger["status"][len(prior):]), resident=points[t]["resident"].tolist(),
                       visible=points[t]["visible"].tolist(), active=ledger["active"], run=ledger["run"],
                       storage=budget(saved[b][t], record, i), cold=int(logs["cold"][:t].sum()),
                       evictions=int((logs["evicted"][:t] < IDLE).sum()), reduced=int(rates[:t].sum()),
                       writes=np.bincount(writes, minlength=6).tolist())
    return dict(rows=rows, permanent=permanent)


def decision(report):
    checks = {}
    for branch, prefix in (("rows", ""), ("permanent", "permanent_")):
        early, failed = [], []
        for key, row in report[branch].items():
            if not row["passed"]:
                (failed if int(key) >= 24000 else early).append(int(key))
        checks[prefix+"early"] = sorted(early)
        checks[prefix+"failed"] = sorted(failed)
        checks[prefix+"accuracy"] = not failed
    checks["advance"] = checks["accuracy"] and checks["permanent_accuracy"] and report["safe"] and report["access"]
    return checks


METRIC = dict(A="joint", Discs="Discs", D="DG", E="E", Breakout="paddle", F="DF", G="DG")


def validate_visits(stored, result, prior, record, events, rates, *, first_block=32):
    """Check the per-visit diagnostic independently, including delayed credit across exits."""
    writes = record["writes"]
    n = len(prior)
    joined = np.r_[prior, writes]
    when = np.zeros(len(joined), int)
    for a, b, _ in H.spans(joined, IDLE):
        first = 32 if a < n else first_block
        for end in range(a+first+32, b+1, 32):
            when[max(a, end-64):end-32] = end
    when = np.maximum(0, when[n:]-n)
    np.testing.assert_array_equal(when > 0, record["incorporated"])
    last = {"G":0}
    checked = []
    for number, (entry, visit) in enumerate(zip(stored, result["visits"], strict=True), 1):
        w, a, b = visit["world"], visit["start"], visit["end"]
        index = WORLDS.index(w)
        slot = int(SLOT[index])
        metric = METRIC[w]
        correct = ((np.arange(a, b) >= a+31) & (writes[a:b] == slot) & (slot != IDLE))
        confirmation = when[a:b][correct & (when[a:b] > 0)]
        first = int(confirmation.min())-a if len(confirmation) else None
        owners = events["residents"][a-1] if a else [4]
        expected = dict(visit=number, world=w, start=a, end=b, length=b-a,
                        absence=a-last[w] if w in last else None, metric=metric,
                        writer=None if slot == IDLE else slot,
                        warm_entry=bool(slot in owners) if slot != IDLE else None,
                        first_write=visit["first_write"], first_confirmation=visit["first_confirmation"],
                        first_eventual_confirmation=first, retained_by_exit=int((confirmation <= b).sum()),
                        retained=len(confirmation), correct_writes=int(correct.sum()),
                        total_writes=int((writes[a:b] < IDLE).sum()),
                        refused=int((record["chosen"][a:b] == Q.REFUSE).sum()),
                        cold=int(events["cold"][a:b][correct].sum()),
                        reduced=int(rates[a:b][correct].sum()),
                        evictions=int((events["evicted"][a:b] < IDLE).sum()))
        for field in ("committed", "live", "discarded"):
            expected[field] = visit["pure"][field]+visit["mixed"][field]
        for label, t in (("before", a), ("after", b), ("mid", a+384 if b-a > 384 else None)):
            for mode, branch in (("", "rows"), ("kept_", "permanent")):
                key = mode+label
                if t is None:
                    expected[key] = None
                else:
                    row = result[branch][str(t)]
                    expected[key] = row["paddle"] if metric == "paddle" else row["Key"]["pct"][metric]
        for k, value in expected.items():
            require(k in entry and entry[k] == value, f"Visit {number} disagrees on {k}")
        last[w] = b
        checked.append(expected)
    return checked


def comparisons(arms, visits):
    """Keep all visits, including those with no gradient. Costs use matched scores."""
    estimates, costs = {}, []
    for w in WORLDS:
        if w in ("A", "Discs"):
            continue
        metrics = estimates[w] = {}
        for branch in ("", "kept_"):
            for stage in ("before", "mid", "after"):
                k = branch+stage
                pair = [(a[k], b[k]) for a, b in zip(visits["One"], visits["Keep"], strict=True)
                        if a["world"] == w and a[k] is not None]
                require(len(pair) == (5 if stage == "mid" else 12), "Incomplete matched readings")
                values = np.asarray(pair, dtype=float)
                delta = float((values[:, 0]-values[:, 1]).mean())
                metrics[k] = dict(n=len(pair), One=float(values[:, 0].mean()), Keep=float(values[:, 1].mean()),
                                  difference=delta)
                if stage != "before" and delta <= -3:
                    costs.append([w, k])
    unique = []
    for branch in ("rows", "permanent"):
        for t in TICKS:
            one, keep = (set(arms[arm][branch][str(t)]["failed"]) for arm in ARMS)
            if one-keep:
                unique.append(dict(branch=branch, tick=t, floors=sorted(one-keep)))
    late = [q for q in unique if q["tick"] >= 24000]
    return dict(means=estimates, deficits=costs, only_one=unique, only_one_late=late,
                possible_cost=bool(costs or unique), late_or_mean_cost=bool(costs or late))


def audit(out, vision, discs, parent, cal, journey, seventh, workers, replay_prefix):
    require(workers > 0 and ARMS == ("One", "Keep") and WORLDS == S.WORLDS, "Unexpected experiment")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    old, prior, opening, hashes = inherit(seventh, ids)
    movie, labels, lengths = recording(out, seventh)
    watched, targets = U.court_questions()
    overlap = U.duplicates(movie, S.questions(watched, S.rule()))
    require(not any(overlap.values()), "Repeated open queries")
    clips, loss = I.observations(out, movie, lengths, model, workers)
    limits = E.training(discs)
    require(limits == json.loads((cal/"bounds.json").read_text()), "Wrong threshold")
    flags = loss.sum(1) > limits["thresholds"]["Maximum"]
    print("Verified input streams, boundaries and overlap", flush=True)
    cases = E.archived(parent/"keys.npz", E.KEYS)
    keys = {w:cases[w] for w in ("A", "D", "Discs")}
    for w, name in (("F", "nearby_keys.npy"), ("E", "letter_keys.npy"), ("Breakout", "breakout_keys.npy")):
        require(A.digest(journey/name) == D.SHA[name], "Changed query file")
        keys[w] = np.load(journey/name)
    truth = {k:y[0].reshape(896, 16) for k, y in W.targets().items()}
    histories = {}
    histories["E"], truth["E"] = L.questions(L.substitution())
    histories["F"], truth["F"] = N.questions(N.rule())
    histories["G"], truth["G"] = N.questions(S.rule())
    keys["G"] = np.load(seventh/"seventh_keys.npy")
    with torch.inference_mode():
        N.S.verify_keys(model, N.G.pixels(histories["G"]), keys["G"])
    record = route(A.features(clips, LENGTH), flags, old)
    D.lookup(record, keys)
    for w in WORLDS:
        np.testing.assert_array_equal(record[w+"_route"][0], old[w+"_route"][-1], strict=True)
    writes = record["writes"]
    if replay_prefix:
        codec, net = V.initial(vision, "cuda")
    points, saved, reports, costs, devices, rates, logs = {}, {}, {}, {}, {}, {}, {}
    for arm in ARMS:
        folder = out/arm
        costs[arm], devices[arm] = trace(folder, source, record, movie)
        logs[arm], rates[arm], points[arm], joined, values = events(folder, prior, hashes, record)
        saved[arm] = snapshots(folder, ids, opening, prior, record, points[arm], joined, values)
        reports[arm] = coverage(prior, record, labels, logs[arm], rates[arm])
        print(arm, "Verified guard, rates and clocks", reports[arm]["total"], flush=True)
        if replay_prefix:
            count = replay(codec, net, base, ids, prior, opening, movie, writes, costs[arm], saved[arm],
                           logs[arm], rates[arm], points[arm], joined, values)
            print(arm, "Replayed optimizer through tick", REPLAY, "updates", count, flush=True)
    common = matched(writes, costs, rates, saved)
    views, decoded, diagnostics = forecasts(out, seventh, saved, record, model, base, ids, histories,
                                            watched[:, :24].copy(), targets, workers)
    print("Verified forecasts", diagnostics, flush=True)
    measured = json.loads((out/"visits.json").read_text())
    visits = {}
    for arm in ARMS:
        report = reports[arm]
        report.update(readings(out/arm, seventh, record, prior, saved[arm], points[arm], logs[arm],
                               rates[arm], views, decoded, truth))
        report.update(decision(report))
        visits[arm] = validate_visits(measured[arm], report, prior, record, logs[arm], rates[arm])
        print(arm, "Failures", report["failed"], report["permanent_failed"], flush=True)
    paired = comparisons(reports, visits)
    archive(out/"summary.json", dict(arms=reports, devices=devices, overlap=overlap, matched=common,
                                     end=LENGTH, forecast_check=diagnostics, **paired,
                                     advance=reports["One"]["advance"]), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "parent", "cal", "journey", "seventh"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true", dest="replay_prefix")
    audit(**vars(parser.parse_args()))
