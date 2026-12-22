"""Task 00356. Audit six-world switching and optimizer replacement on confirmation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import buffer_check as H
import cadence_tape as tapes
import circuit_check as U
import competition_check as L
import cross_check as X
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import fourth_check as J
import interleave_check as I
import nearby_check as N
import packed_check as P
import relative_check as R
import repack_check as D
import shift_check as G
import spread_check as S
import synapse_check as Y
import transition_check as T
import twokeys_check as K
import vectors_check as V
import veto_check as Q
import writer_check as W

SEED, PERIOD, LENGTH, IDLE = 356, 800, 48000, 4
ARMS = ("Parked", "Replace")
WORLDS = (*U.WORLDS, "F")
KEY = np.array([0, 0, 2, 3, 1, 4])
SLOT = np.array([4, 4, 1, 2, 0, 3])
SELECTION = "e4234d85f41e428bf40868a6a75896533eeeb50ea4634241b7106b5cf93820de"
TRACE = "7edfb2cd872e9e73d1f594d99dd8e3b9a4a08003d0f79e4494802221c4374011"
BLOCKS = "b0bc8e101d27209b754c0bd32bac18d449da6284b5641dacd62bf2fac28d8416"
VISIBLE = "5ce6f44be6a59cff9ba4964edcaa9739ba65699dee5618ddfe761ed590d55f74"
STORED = "8fe534349bff44e705a394965ef9010893311c3945a94b924f2f902dd4ab99f3"
PENDING = "01604c49c3fcc0e6ea5717209702f9c4c354e195ae9fe150cdecb001d1ba4d67"


def order():
    rng = np.random.default_rng(SEED)
    edges = [iter(rng.permutation(np.repeat(np.delete(np.arange(6), j), 2))[::-1]) for j in range(6)]
    trail = []
    def walk(u):
        for v in edges[u]:
            walk(int(v))
        trail.append(u)
    walk(5)
    vertices = np.array(trail[::-1], np.uint8)
    require(len(vertices) == 61 and vertices[0] == vertices[-1] == 5, "Incomplete circuit")
    matrix = np.bincount(6*vertices[:-1]+vertices[1:], minlength=36).reshape(6, 6)
    np.testing.assert_array_equal(matrix, 2*(1-np.eye(6, dtype=int)))
    return vertices[1:]


def pages():
    seen = E.known()
    for w, lo, hi in E.FRESH:
        if w != "Discs":
            seen.update(X.identity(S.grid(w, j)) for j in range(lo, hi))
    for seed, n in ((303, 64), (320, 224), (327, 224)):
        rng = np.random.default_rng(seed)
        seen.update(X.identity(rng.permutation(16).astype(np.uint8)) for _ in range(n))
    rules = {3: L.substitution(), 5: N.rule()}
    for rule in rules.values():
        seen.update(X.identity(b) for b in L.orbit(G.grids(), rule).reshape(-1, 16))
    for seed, n in ((321, 16), (324, 16), (332, 80), (333, 96), (342, 36), (348, 36),
                    (353, 36), (354, 96)):
        for i in range(n):
            b = np.random.default_rng([seed, i, 0]).permutation(16).astype(np.uint8)
            if seed in (333, 354) or (seed in (342, 348, 353) and i % 3 == 2):
                seen.update(X.identity(x) for x in L.orbit(b, rules[5 if seed == 354 else 3]))
            else:
                seen.add(X.identity(b))
    boards = np.empty((40, 16), np.uint8)
    phase = np.empty(40, np.uint8)
    images = {}
    for i in range(40):
        w = (0, 2, 3, 5)[i % 4]
        b = boards[i] = np.random.default_rng([SEED, i, 0]).permutation(16).astype(np.uint8)
        phase[i] = np.random.default_rng([SEED, i, 1]).integers(7)
        moves = L.orbit(b, rules[w]) if w in rules else X.pages(WORLDS[w], b)
        distinct = {X.identity(x) for x in moves}
        require(seen.isdisjoint(distinct), "Previous training or open board overlap")
        seen.update(distinct)
        images[w, i//4] = G.pixels(moves)[((np.arange(PERIOD)+phase[i])//7) % 16]
    return boards, phase, images


def recording(out, repack):
    labels = np.repeat(order(), PERIOD)
    require(A.digest(repack/"frames.npy") == D.SHA["frames.npy"], "Different incoming recording")
    prior = np.load(repack/"frames.npy", mmap_mode="r")
    movie = np.load(out/"frames.npy", mmap_mode="r")
    require(movie.shape == (LENGTH+31, 64, 64) and movie.dtype == np.uint8, "Wrong movie shape")
    np.testing.assert_array_equal(movie[:31], prior[-31:], strict=True)
    boards, phase, images = pages()
    discs = E.motion(np.zeros(16, int), n=500, seed=SEED).reshape(-1, 64, 64)
    config = tapes.make_config(tapes.environments()["court"], auto_reset=True)
    court = np.empty_like(discs)
    simulation = tapes.make_world(1, config, seed=SEED)
    court[0] = simulation.observe()["image"][0, ..., 0]
    action = np.zeros((1, 3))
    events = np.zeros(len(court), bool)
    for i in range(1, len(court)):
        obs, _, _, info = simulation.step(action)
        events[i] = info["success"][0]
        court[i] = obs["image"][0, ..., 0]
    success = np.zeros(LENGTH, bool)
    success[labels == 4] = events
    with np.load(out/"stream.npz") as f:
        fields = dict(boards=boards, phase=phase, success=success, labels=labels, order=labels[::PERIOD])
        require(set(f) == set(fields), "Wrong stream metadata")
        for k, v in fields.items():
            np.testing.assert_array_equal(f[k], v, strict=True, err_msg=k)
    for j, w in enumerate(WORLDS):
        if w in ("Discs", "Breakout"):
            data = discs if w == "Discs" else court
        else:
            data = np.concatenate([images[j, v] for v in range(10)])
        np.testing.assert_array_equal(movie[31:][labels == j], data, strict=True)
    return movie, labels


def questions(court):
    yield from U.questions(court)
    indices = (np.arange(-23, 9)[None, :]+np.arange(7)[:, None])//7
    upcoming = L.orbit(G.grids(), N.rule())[indices]
    yield "F", G.pixels(upcoming.transpose(0, 2, 1, 3).reshape(896, 32, 16))


def inherit(repack, ids):
    folder = repack/"Cede"
    record = E.archived(folder/"selection.npz", SELECTION)
    prior = E.archived(folder/"training.npz", TRACE)["chosen"]
    np.testing.assert_array_equal(record["writes"], prior, strict=True)
    np.testing.assert_array_equal(record["mapping"][-1], [4, 0, 1, 2, 3])
    blocks = E.archived(folder/"blocks.npz", BLOCKS)
    hashes = dict(zip(blocks["tick"].tolist(), blocks["sha256"], strict=True))
    start = []
    for key, digest in (("48000", VISIBLE), ("slow_48000", STORED)):
        point = E.archived(folder/f"{key}.npz", digest)
        np.testing.assert_array_equal(point["indices"], ids, strict=True)
        np.testing.assert_array_equal(point["resident"], [1, 3])
        start.append(tuple(point[k] for k in ("values", "moments", "steps")))
    pending = E.archived(folder/"pending_48000.npz", PENDING)
    start.append(tuple(pending[k] for k in ("values", "moments", "step")))
    ledger = H.ledger(prior, IDLE)
    require(ledger["run"] == pending["run"] == 442 and ledger["active"] == pending["active"] == 3,
            "Incorrect inherited tail")
    np.testing.assert_array_equal(H.digest(*start[2]), hashes[ledger["pending"]], strict=True)
    return record, prior, start, hashes


def router(old, features, flags, ticks):
    s, n, h, m = (old[k][-1].copy() for k in D.FIELDS)
    previous = int(old["chosen"][-1])
    run = int(np.cumprod(old["chosen"][-31:][::-1] == previous).sum())
    length = len(flags)
    similarity, threshold = np.empty((2, length), np.float64)
    chosen = np.full(length, Q.REFUSE, np.uint8)
    rescued = np.zeros(length, bool)
    writes = np.full(length, IDLE, np.uint8)
    snapshots = [(s.copy(), n.copy(), h.copy(), m)]
    for t, (x, flag) in enumerate(zip(features, flags, strict=True)):
        j, similarity[t], threshold[t], rescued[t] = R.admit(x, flag, s, n, h, previous)
        run = 0 if j == Q.REFUSE else run+1 if j == previous else 1
        previous = chosen[t] = j
        if j != Q.REFUSE:
            if m[j] in (1, 3):
                s[j] += x
                n[j] += 1
                h[j] += flag
            if run >= H.BLOCK and m[j] != IDLE:
                writes[t] = m[j]
        if t+1 in ticks:
            snapshots.append((s.copy(), n.copy(), h.copy(), m))
    fields = dict(zip(D.FIELDS, map(np.stack, zip(*snapshots, strict=True)), strict=True))
    fields.update({k: np.zeros(length, bool) for k in ("split", "cede", "requests", "held")})
    record = dict(**fields, ticks=np.asarray(ticks, np.int64), chosen=chosen, rescued=rescued,
                  parent=np.int64(1), threshold=threshold, similarity=similarity)
    parked = np.where(np.isin(writes, (1, 3)), writes, IDLE).astype(np.uint8)
    return record, dict(Parked=parked, Replace=writes)


def trace(folder, source, digest, movie, ticks, record, writes):
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm=folder.name, source=source, seed=SEED, saves=list(ticks), resume_sha256=digest,
                    source_arm="Cede", lr=A.LR, private=15808, shared=2683392, block=H.BLOCK)
    require(set(info) == set(expected) | {"device", "torch", "cuda"}
            and all(info[k] == v for k, v in expected.items()), "Changed trial settings")
    K.selection(folder/"selection.npz", dict(record, writes=writes))
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Wrong update fields")
        raw = hashlib.sha256(movie[:len(writes)+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(raw, np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], writes, strict=True)
        costs = f["losses"]
    require(costs.shape == (len(writes), 2) and costs.dtype == np.float32 and np.isfinite(costs).all()
            and (costs[writes == IDLE] == -1).all() and (costs[writes < IDLE] >= 0).all(),
            "Bad loss trace")
    return costs, info["device"]


def timeline(writes, ticks, active, age, residents, committed, live):
    """Advance logical clocks and eviction order, independent of stored checkpoint metadata."""
    owner = list(map(int, residents))
    slow = np.zeros(IDLE, np.int64)
    slow[owner] = committed
    clock = int(live)
    cold = np.zeros(len(writes), bool)
    evicted = np.full(len(writes), IDLE, np.uint8)
    history = np.empty((len(writes), 2), np.uint8)
    checkpoints = {}

    def save(t):
        shown = slow.copy()
        visible = owner.copy()
        if active != IDLE:
            shown[active] = clock
            if active not in visible:
                visible[0] = active
        checkpoints[t] = dict(active=active, run=age, slow=slow.copy(), live=shown,
                              resident=np.asarray(owner, np.int64), visible=np.asarray(visible, np.int64))

    save(0)
    for i, target in enumerate(map(int, writes)):
        if target != active:
            active, age = target, 0
            if active != IDLE:
                cold[i] = active not in owner
                clock = int(slow[active]) if not cold[i] else 0
        if active != IDLE:
            clock += 1
            age += 1
            if age >= 64 and age % 32 == 0:
                if active in owner:
                    owner.remove(active)
                else:
                    evicted[i] = owner.pop(0)
                    slow[evicted[i]] = 0
                owner.append(active)
                slow[active] = clock-32
        history[i] = owner
        if i+1 in ticks:
            save(i+1)
    return dict(cold=cold, evicted=evicted, residents=history), checkpoints


def events(folder, prior, writes, ticks, opening, hashes):
    prior_plan = H.ledger(prior, IDLE)
    logs, points = timeline(writes, ticks, prior_plan["active"], prior_plan["run"],
                            (1, 3), opening[1][2], opening[0][2][1])
    with np.load(folder/"events.npz") as f:
        require(set(f) == set(logs), "Unexpected event fields")
        for k, v in logs.items():
            np.testing.assert_array_equal(f[k], v, strict=True, err_msg=k)
    plan = H.ledger(np.r_[prior, writes], IDLE)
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


def verify_value(v, digest):
    require(hashlib.sha256(v.tobytes()).digest() == digest.tobytes(), "Retired value digest changed")


def snapshots(folder, ids, ticks, opening, prior, writes, hashes, values, points):
    joined = np.r_[prior, writes]
    origin = H.ledger(prior, IDLE)
    visible, slow, pending = {}, {}, {}
    for t in ticks:
        plan = H.ledger(joined[:len(prior)+t], IDLE)
        info = points[t]
        require(info["active"] == plan["active"] and info["run"] == plan["run"], "Wrong run lifetime")
        owners, shown = info["resident"], info["visible"]
        slow[t] = D.state(folder/f"slow_{t}.npz", ids, owners, info["slow"])
        visible[t] = D.state(folder/f"{t}.npz", ids, shown, info["live"])
        pending[t] = H.pending_state(folder/f"pending_{t}.npz", len(ids), plan, info["slow"], hashes)
        for j, when in enumerate(plan["confirmed"]):
            if when in values:
                verify_value(slow[t][0][j], values[when])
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


def replay_prefix(codec, net, base, ids, prior, opening, movie, writes, costs, saved,
                  hashes, values, events, points):
    """Replay the inherited tail, switches and cold AdamW starts with ordinary tensors."""
    visible, slow, pending = saved
    start = len(prior)
    incoming = H.ledger(prior, IDLE)
    trajectory = {incoming["pending"]: opening[2]}

    def committed(j, when, cold=False):
        if when in trajectory:
            point = trajectory[when]
        else:
            require(when == incoming["confirmed"][j], "Unexpected earlier confirmation")
            point = ((opening[1][0][j], None, None) if j not in (1, 3)
                     else D.row(opening[1], j, [1, 3]))
        if cold:
            return point[0], np.zeros((2, len(ids)), np.float32), np.int64(0)
        require(point[1] is not None, "Missing moments on warm activation")
        return point

    joined = np.r_[prior, writes[:1000]]
    for a, b, j in H.spans(writes[:1000], IDLE):
        if not a and j == incoming["active"]:
            point = D.row(opening[0], j, [1, 3])
        else:
            past = H.ledger(joined[:start+a], IDLE)
            point = committed(j, past["confirmed"][j], events["cold"][a])
        marks = {i-start for i in values if start+a < i <= start+b} | {b}
        if a < 500 <= b:
            marks.add(500)
        for stop in sorted(marks):
            v, m, loss = P.replay(codec, net, base, ids, point, movie[a:stop+31].copy(), A.LR)
            np.testing.assert_array_equal(loss, costs[a:stop], strict=True)
            point = trajectory[start+stop] = v, m, np.int64(point[2]+stop-a)
            if start+stop in hashes:
                np.testing.assert_array_equal(H.digest(*point), hashes[start+stop], strict=True)
                verify_value(v, values[start+stop])
            a = stop
    ledger = H.ledger(joined[:start+500], IDLE)
    owners, shown = points[500]["resident"], points[500]["visible"]
    for j in owners:
        T.equal_state(D.row(slow[500], j, owners), committed(j, ledger["confirmed"][j]))
    for j in shown:
        expected = trajectory[start+500] if j == ledger["active"] else committed(j, ledger["confirmed"][j])
        T.equal_state(D.row(visible[500], j, shown), expected)
    if ledger["pending"] is not None:
        T.equal_state(pending[500], trajectory[ledger["pending"]])


def grade(row):
    pct = row["Key"]["pct"]
    paddle = J.rate(row["Key"], "paddle")
    early = (min(pct["joint"], pct["DF"]) >= 50 and min(pct["D"], pct["E"]) >= 65
             and pct["Discs"] >= 40 and paddle >= 45)
    failed = Y.floors(pct)
    if pct["DF"] < 60:
        failed.append("DF")
    if paddle < 70:
        failed.append("paddle")
    row.update(paddle=paddle, ball=J.rate(row["Key"], "ball"), screen=early,
               passed=not failed, failed=failed)


def coverage(prior, writes, raw, labels, logs):
    """Attribute each update to the causal window, even if confirmed in another visit."""
    n = len(writes)
    labels = labels[:n]
    ledger = H.ledger(np.r_[prior, writes], IDLE)
    status = ledger["status"][len(prior):]
    modes = H.ledger(prior, IDLE)["status"]
    pure = np.arange(n) % PERIOD >= 31
    actual = writes < IDLE
    wrong = actual & (writes != SLOT[labels])
    accepted = raw != Q.REFUSE
    stored = status == H.STORED

    def counts(ix):
        def count(selection):
            return int((ix & selection).sum())
        return dict(total=int(ix.sum()), refused=count(~accepted), accepted=count(accepted),
                    wrong_key=count(accepted & (raw != KEY[labels])),
                    writes=count(actual), wrong_write=count(wrong), wrong_committed=count(wrong & stored),
                    correct_committed=count(~wrong & stored), cold=count(logs["cold"]),
                    evictions=count(logs["evicted"] < IDLE), **H.counts(status[ix]))

    by_world = {w: counts(pure & (labels == i)) for i, w in enumerate(WORLDS)}
    visits = []
    directions = {a: {b: [] for b in WORLDS if b != a} for a in WORLDS}
    for i in range(0, n, PERIOD):
        start, end = i+1, min(i+PERIOD, n)
        mask = np.arange(n)//PERIOD == i//PERIOD
        a = WORLDS[labels[i-1]] if i else "F"
        b = WORLDS[labels[i]]
        directions[a][b].append(start)
        visits.append(dict(source=a, world=b, start=start, end=end, pure=counts(pure & mask),
                           mixed=counts(~pure & mask)))
    mixed = counts(~pure)
    misrouted = counts(pure)["wrong_committed"]
    access = (all(by_world[k]["correct_committed"] for k in ("D", "E", "F", "Breakout"))
              and not misrouted and not mixed["committed"])
    promoted = H.counts(ledger["status"][:len(prior)][modes == H.LIVE])
    cold, evicted = logs["cold"], logs["evicted"]
    return dict(coverage=by_world, visits=visits, directions=directions, mixed=mixed, pure=counts(pure),
                access=access, cold=int(cold.sum()), evictions=int((evicted < IDLE).sum()),
                cold_by_slot=np.bincount(writes[cold], minlength=4).tolist(),
                evicted_by_slot=np.bincount(evicted[evicted < IDLE], minlength=4).tolist(),
                inherited_tail=promoted, **H.counts(status))


def summarize(folder, repack, ticks, record, prior, writes, labels, saved, decoded, truth,
              copied, logs, points):
    rows, permanent = {}, {}
    for i, t in enumerate(ticks):
        keys = {w: record[w+"_route"][i] for w in WORLDS}
        ledger = H.ledger(np.r_[prior, writes[:t]], IDLE)
        for j, (prefix, branch) in enumerate((("", rows), ("permanent_", permanent))):
            row = branch[str(t)] = N.scores(decoded[j, t], keys, truth, copied)
            require(row == json.loads((folder/f"{prefix}score_{t}.json").read_text()),
                    f"Wrong {folder.name} {prefix}score at {t}")
            if not t:
                require(row == json.loads((repack/"Cede"/f"{prefix}score_48000.json").read_text()),
                        "Previous endpoint not reproduced")
            grade(row)
            row.update(A.changes(saved[j][t], saved[j][0]))
            row.update(H.counts(ledger["status"][len(prior):]),
                       resident=points[t]["resident" if j else "visible"].tolist(),
                       cold=int(logs["cold"][:t].sum()), evictions=int((logs["evicted"][:t] < IDLE).sum()),
                       active=ledger["active"], run=ledger["run"],
                       writes=np.bincount(writes[:t], minlength=5).tolist())
    late = [str(t) for t in ticks if t >= 24000]
    summary = coverage(prior, writes, record["chosen"], labels, logs)
    failed = [int(t) for t in late if not rows[t]["passed"]]
    slow_failed = [int(t) for t in late if not permanent[t]["passed"]]
    accuracy = len(late) == 7 and not failed
    stable = len(late) == 7 and not slow_failed
    summary.update(rows=rows, permanent=permanent, proceed=rows["6000"]["screen"], failed=failed,
                   permanent_failed=slow_failed, accuracy=accuracy, permanent_accuracy=stable,
                   live_only=sorted(set(slow_failed)-set(failed)), advance=accuracy and summary["access"])
    return summary


def paired(results, ticks):
    """Give differences for each measured quantity, including skills without update access."""
    shifts = {}
    for field in ("rows", "permanent"):
        rows = {}
        for t in ticks:
            first, second = (results[a][field][str(t)] for a in ARMS)
            change = {k: x-first["Key"]["pct"][k] for k, x in second["Key"]["pct"].items()}
            change.update({k: second[k]-first[k] for k in ("ball", "paddle")})
            rows[str(t)] = change
        late = [rows[str(t)] for t in ticks if t >= 24000]
        means = {k: sum(x[k] for x in late)/len(late) for k in rows["0"]} if late else None
        shifts[field] = dict(shift=rows, late_mean=means)
    return shifts


def audit(out, repack, vision, discs, letter, parent, cal, arms, workers, replay):
    require(workers > 0 and sorted(arms) == sorted(ARMS), "Expected both arms")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with np.load(out/"Parked"/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, LENGTH), "Wrong horizon")
    ticks = tuple(t for t in L.SAVES if t <= end)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    old, prior, opening, hashes = inherit(repack, ids)
    movie, labels = recording(out, repack)
    watched, targets = U.court_questions()
    overlap = U.duplicates(movie, questions(watched))
    require(not any(overlap.values()), "Repeated open query. Exclude the duplicate before scoring.")
    print("Verified continuous observations and zero repeated open histories", flush=True)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    clips, losses = I.observations(out, movie, np.full(60, PERIOD), model, workers)
    limits = E.training(discs)
    require(limits == json.loads((cal/"bounds.json").read_text()), "Changed threshold")
    flags = losses[:end].sum(1) > limits["thresholds"]["Maximum"]
    record, planned = router(old, A.features(clips[:end+28], end), flags, ticks)
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    cases = E.archived(parent/"keys.npz", E.KEYS)
    keys = {w: cases[w] for w in ("A", "D", "Discs")}
    for w, name in (("F", "nearby_keys.npy"), ("E", "letter_keys.npy"), ("Breakout", "breakout_keys.npy")):
        require(A.digest(repack/name) == A.digest(out/name) == D.SHA[name], "Changed "+name)
        keys[w] = np.load(out/name)
    D.lookup(record, keys)
    for w in WORLDS:
        np.testing.assert_array_equal(record[w+"_route"][0], old[w+"_route"][-1], strict=True)
    saved, logs, clocks, devices, costs = {}, {}, {}, {}, {}
    if replay:
        codec, net = V.initial(vision, "cuda")
    for arm in arms:
        folder, writes = out/arm, planned[arm]
        costs[arm], devices[arm] = trace(folder, source, A.digest(repack/"Cede"/"48000.npz"),
                                         movie, ticks, record, writes)
        logs[arm], clocks[arm], joined, values = events(folder, prior, writes, ticks, opening, hashes)
        saved[arm] = snapshots(folder, ids, ticks, opening, prior, writes, joined, values, clocks[arm])
        print(arm, "Verified logical slots, every promotion, retirement and clock", flush=True)
        if replay:
            replay_prefix(codec, net, base, ids, prior, opening, movie, writes, costs[arm], saved[arm],
                          joined, values, logs[arm], clocks[arm])
            print(arm, "Verified first 1000 ticks including optimizer histories", flush=True)
    require(len(set(devices.values())) == 1, "Mismatched hardware")
    first = int(np.flatnonzero(planned["Parked"] != planned["Replace"])[0])
    np.testing.assert_array_equal(costs["Parked"][:first], costs["Replace"][:first], strict=True)
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    history, truth["E"] = L.questions(L.substitution())
    nearby, truth["F"] = N.questions(N.rule())
    court = watched[:, :24].copy()
    copied = Q.court_counts(J.detect(court[:, -1].copy(), targets, {}))
    # Keep one shared forecast inventory while identifying both arms at each reading.
    stride = LENGTH+1
    combined = [{arm*stride+t: saved[name][j][t] for arm, name in enumerate(ARMS) for t in ticks}
                for j in (0, 1)]
    views = N.forecasts(out, repack, combined, base["weights"].numpy()[ids], model, base, ids, history,
                        nearby, court, targets, workers)
    results = {}
    for i, arm in enumerate(ARMS):
        decoded = {(j, t): views[j, i*stride+t] for j in (0, 1) for t in ticks}
        result = summarize(out/arm, repack, ticks, record, prior, planned[arm], labels, saved[arm], decoded,
                           truth, copied, logs[arm], clocks[arm])
        results[arm] = result
        print(arm, "Cold, evictions, access, failures", result["cold"], result["evictions"],
              result["access"], result["failed"], flush=True)
    proceed = any(x["proceed"] for x in results.values())
    require(end == 6000 or proceed, "Invalid continuation")
    report = dict(arms=results, end=end, device=devices["Parked"], first_difference=first+1, block=H.BLOCK,
                  overlap=overlap, proceed=proceed, advance=results["Replace"]["advance"],
                  replace_minus_parked=paired(results, ticks))
    archive(out/"summary.json", report, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "repack", "vision", "discs", "letter", "parent", "cal"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    audit(**vars(parser.parse_args()))
