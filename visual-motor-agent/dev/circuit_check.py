"""Task 00353. Reconstruct five-world visits, admissions, optimizer states and both readings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
import torch

import absence_check as A
import bound_check as B
import buffer_check as H
import cadence_tape as tapes
import cede_check as C
import competition_check as L
import cross_check as X
import cross_discs
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import fourth_check as J
import interleave_check as I
import relative_check as R
import shift_check as G
import spread_check as S
import synapse_check as Y
import transition_check as T
import twokeys_check as K
import vectors_check as V
import veto_check as Q
import writer_check as W

SEED, LENGTH, PERIOD = 353, 48000, 800
WORLDS = ("A", "Discs", "D", "E", "Breakout")
KEY = np.array([0, 0, 2, 3, 1])
SLOT = np.array([3, 3, 1, 2, 0])
SELECTION = "69e62eaf4ddba4f6f84675225a420b6225fea367e3804e0d5cea973bf77a33e2"
TRACE = "b70fbfe5c0fc731481948a70b2352733fe6e2d35cce4d58be5d1286c381a2f6c"
BLOCKS = "1b87bc4e5087403c554e761e4a234115cdce0f6b283ee76318bc57208a6ed44a"
VISIBLE = "4ca964666934c1de0158989883130673bede0821f8175232a4c339afb3ed175c"
STORED = "60c8a859d495f880363e4dc0de800742579e98eb73833ae060776e7a01fcc428"
PENDING = "2704043b2c12edcca0e910d0b01992d402cad035bce05a3ccd3fb6a54d53e0cf"
OPENING = "2cff2d48db63ecfa920660cacbea6fe8edc87c3458347c9ec45f46c2ca72d817"
PREVIOUS = "c309327726bf239f6eed023cf9065367aa253076739d96f87018bd04d104a314"


def order():
    """Traverse each of the 60 shuffled directed edges from the inherited court."""
    rng = np.random.default_rng(SEED)
    edges = [iter(rng.permutation(np.repeat(np.delete(np.arange(5), j), 3))[::-1]) for j in range(5)]
    trail = []
    def walk(u):
        for v in edges[u]:
            walk(int(v))
        trail.append(u)
    walk(4)
    vertices = np.array(trail[::-1], np.uint8)
    require(len(vertices) == 61 and vertices[0] == vertices[-1] == 4, "Incomplete circuit")
    matrix = np.bincount(5*vertices[:-1]+vertices[1:], minlength=25).reshape(5, 5)
    np.testing.assert_array_equal(matrix, 3*(1-np.eye(5, dtype=int)))
    return vertices[1:]


def pages():
    successor = L.substitution()
    seen = E.known()
    for w, lo, hi in E.FRESH:
        if w != "Discs":
            seen.update(X.identity(S.grid(w, j)) for j in range(lo, hi))
    for seed, n in ((303, 64), (320, 224), (327, 224)):
        rng = np.random.default_rng(seed)
        seen.update(X.identity(rng.permutation(16).astype(np.uint8)) for _ in range(n))
    seen.update(X.identity(b) for b in L.orbit(G.grids(), successor).reshape(-1, 16))
    for seed, n in ((321, 16), (324, 16), (332, 80), (333, 96), (342, 36), (348, 36)):
        for i in range(n):
            b = np.random.default_rng([seed, i, 0]).permutation(16).astype(np.uint8)
            if seed == 333 or (seed in (342, 348) and i % 3 == 2):
                seen.update(X.identity(x) for x in L.orbit(b, successor))
            else:
                seen.add(X.identity(b))
    boards = np.empty((36, 16), np.uint8)
    phase = np.empty(36, np.uint8)
    images = {}
    for i in range(36):
        w = (0, 2, 3)[i % 3]
        b = boards[i] = np.random.default_rng([SEED, i, 0]).permutation(16).astype(np.uint8)
        phase[i] = np.random.default_rng([SEED, i, 1]).integers(7)
        moves = L.orbit(b, successor) if w == 3 else X.pages(WORLDS[w], b)
        identities = {X.identity(x) for x in moves}
        require(seen.isdisjoint(identities), "Repeated letter board or open orbit")
        seen.update(identities)
        images[w, i//3] = G.pixels(moves)[((np.arange(PERIOD)+phase[i])//7) % 16]
    return boards, phase, images


def contexts(frames):
    """Hash each frame once, then test all possible 24-frame histories."""
    digest = [hashlib.sha256(x).digest() for x in frames]
    return {b"".join(digest[i:i+24]) for i in range(len(digest)-23)}


def independent(movie, previous):
    fresh = contexts(movie)
    for prior in previous:
        require(fresh.isdisjoint(contexts(prior)), "Repeated motion training history")


def recording(out, relative):
    labels = np.repeat(order(), PERIOD)
    require(A.digest(relative/"frames.npy") == PREVIOUS, "Wrong prior movie")
    past = np.load(relative/"frames.npy", mmap_mode="r")
    movie = np.load(out/"frames.npy", mmap_mode="r")
    require(movie.shape == (LENGTH+31, 64, 64) and movie.dtype == np.uint8, "Wrong movie format")
    np.testing.assert_array_equal(movie[:31], past[-31:], strict=True)
    boards, phase, images = pages()
    prior = (E.motion(np.zeros(24, int), n=500, seed=s).reshape(-1, 64, 64) for s in (342, 348))
    discs = E.motion(np.zeros(20, int), n=500, seed=SEED).reshape(-1, 64, 64)[:9600]
    independent(discs, prior)
    cfg = tapes.make_config(tapes.environments()["court"], auto_reset=True)
    sim = tapes.make_world(1, cfg, seed=SEED)
    court = np.empty_like(discs)
    court[0] = sim.observe()["image"][0, ..., 0]
    action = np.zeros((1, 3))
    events = np.zeros(len(court), bool)
    for t in range(1, len(court)):
        obs, _, _, info = sim.step(action)
        court[t] = obs["image"][0, ..., 0]
        events[t] = info["success"][0]
    independent(court, [past[31:]])
    success = np.zeros(LENGTH, bool)
    success[labels == 4] = events
    with np.load(out/"stream.npz") as f:
        expected = dict(boards=boards, phase=phase, labels=labels, order=labels[::PERIOD], success=success)
        require(set(f) == set(expected), "Wrong stream metadata")
        for k, x in expected.items():
            np.testing.assert_array_equal(f[k], x, strict=True, err_msg=k)
    for w, data in enumerate(WORLDS):
        if w == 1:
            actual = discs
        elif w == 4:
            actual = court
        else:
            actual = np.concatenate([images[w, j] for j in range(12)])
        np.testing.assert_array_equal(movie[31:][labels == w], actual, strict=True, err_msg=data)
    return movie, labels


def inherit(relative, ids):
    folder = relative/"Cede"
    routing = E.archived(folder/"selection.npz", SELECTION)
    before = E.archived(folder/"training.npz", TRACE)["chosen"]
    blocks = E.archived(folder/"blocks.npz", BLOCKS)
    hashes = dict(zip(blocks["tick"].tolist(), blocks["sha256"], strict=True))
    np.testing.assert_array_equal(before, routing["writes"], strict=True)
    np.testing.assert_array_equal(routing["mapping"][-1], [3, 0, 1, 2])
    start = []
    for name, digest in (("48000", VISIBLE), ("slow_48000", STORED)):
        point = E.archived(folder/f"{name}.npz", digest)
        np.testing.assert_array_equal(point["indices"], ids, strict=True)
        start.append(tuple(point[k] for k in ("values", "moments", "steps")))
    pending = E.archived(folder/"pending_48000.npz", PENDING)
    start.append(tuple(pending[k] for k in ("values", "moments", "step")))
    plan = H.ledger(before, 3)
    require(plan["run"] == pending["run"] == 47958 and plan["active"] == pending["active"] == 0,
            "Incorrect inherited tail")
    np.testing.assert_array_equal(H.digest(*start[-1]), hashes[plan["pending"]], strict=True)
    return routing, before, hashes, start


def trace(folder, relative, source, ticks, movie, record):
    expected = dict(arm="Cede", source=source, source_arm="Cede", seed=SEED, block=H.BLOCK,
                    saves=list(ticks), resume_sha256=A.digest(relative/"Cede"/"48000.npz"),
                    private=15808, shared=2683392, lr=A.LR)
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"device", "torch", "cuda"}
            and all(info[k] == v for k, v in expected.items()), "Wrong trial settings")
    K.selection(folder/"selection.npz", record)
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Wrong update fields")
        raw = hashlib.sha256(movie[:ticks[-1]+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(raw, np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], record["writes"], strict=True)
        costs = f["losses"]
    A.C.validate_costs(costs, record["writes"])
    return costs, info["device"]


def snapshots(folder, ticks, ids, opening, before, writes, hashes):
    joined = np.r_[before, writes]
    visible, slow, pending = {}, {}, {}
    for t in ticks:
        applied = joined[:LENGTH+t]
        plan = H.ledger(applied, 3)
        baseline = H.ledger(before, 3)["status"]
        stored = (opening[1][2]+np.bincount(applied[plan["status"] == H.STORED], minlength=3)
                  -np.bincount(before[baseline == H.STORED], minlength=3))
        live = stored+np.bincount(applied[plan["status"] == H.LIVE], minlength=3)
        visible[t] = H.state(folder/f"{t}.npz", ids, live)
        slow[t] = H.state(folder/f"slow_{t}.npz", ids, stored)
        pending[t] = H.pending_state(folder/f"pending_{t}.npz", len(ids), plan, stored, hashes)
        for j, when in enumerate(plan["confirmed"]):
            if when is None:
                T.equal_state(H.row(slow[t], j), H.row(opening[1], j))
            else:
                np.testing.assert_array_equal(H.digest(*H.row(slow[t], j)), hashes[when], strict=True)
            if j != plan["active"]:
                T.equal_state(H.row(visible[t], j), H.row(slow[t], j))
        if plan["pending"] == LENGTH+t:
            T.equal_state(H.row(visible[t], plan["active"]), pending[t])
    for branch, old in zip((visible, slow, pending), opening, strict=True):
        T.equal_state(branch[0], old)
    return visible, slow, pending


def court_questions():
    """Rebuild the regular open rows, with all eight future frames for the overlap check."""
    data = np.empty((1024, 32, 64, 64), np.uint8)
    targets = []
    for seed, rows in zip(J.OPEN, np.split(data, 4), strict=True):
        court = J.M.Exam(tapes.environments()["court"], seed=seed)
        e = np.repeat(np.arange(16), 16)
        t = np.tile(200+125*np.arange(16), 16)
        rows[:] = court.frames[e[:, None], t[:, None]+np.arange(-23, 9)]
        target = court.things(e, t+8)
        require(tuple(obj["kind"] for obj in target) == J.KINDS and J.M.HOLD == 2, "Bad court metric")
        targets.append(target)
    require(hashlib.sha256(data[:, :24].copy()).hexdigest() == J.HISTORY, "Changed open court rows")
    return data, targets


def duplicates(movie, cases):
    """Confirm prospective frame matches by direct byte equality, including crossed visits."""
    starts = {}
    for t, frame in enumerate(movie):
        starts.setdefault(hashlib.sha256(frame).digest(), []).append(t)
    found = {}
    for world, rows in cases:
        pairs = []
        for i, row in enumerate(rows):
            for t in starts.get(hashlib.sha256(row[0]).digest(), ()):
                if np.array_equal(movie[t:t+24], row[:24]):
                    pairs.append(dict(row=i, start=t-30, end=t+1, full=np.array_equal(movie[t:t+32], row)))
        found[world] = pairs
    return found


def questions(court):
    yield "Breakout", court
    yield "Discs", np.concatenate(cross_discs.cases(), axis=1)
    offsets = (np.arange(-23, 9)[None, :]+np.arange(7)[:, None])//7
    for w in ("A", "D", "E"):
        orbit = L.orbit(G.grids(), L.substitution()) if w == "E" else X.pages(w, G.grids())
        ids = orbit[offsets].transpose(0, 2, 1, 3).reshape(896, 32, 16)
        yield w, G.pixels(ids)


def forecasts(out, relative, saved, reference, model, base, ids, histories, court, targets, workers):
    inputs = L.probes(model, histories)
    inputs["Breakout"] = J.probes(model, court)["Breakout"]
    views, private = {}, {}
    for index, branch in enumerate(saved[:2]):
        for t, point in branch.items():
            names = []
            for values in (*point[0], reference):
                token = Q.fingerprint(values)
                private[token] = values
                names.append(token)
            views[index, t] = names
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
        if token in views[0, 0]:
            with np.load(relative/"forecasts"/f"{token}.npz") as prior:
                require(set(data) == set(prior), "Wrong previous forecasts")
                for k, x in data.items():
                    np.testing.assert_array_equal(x, prior[k], strict=True)
        ii, error, expected = cpu.pop("Breakout")
        cost, pixels, sample = (data.pop("Breakout_"+k) for k in ("loss", "pixels", "sample"))
        decoded = Y.decode(data, cpu, token[:12])
        require(cost.shape == (1024, 2) and cost.dtype == np.float32 and (cost >= 0).all()
                and np.isfinite(cost).all() and pixels.shape == (1024, 64, 64) and pixels.dtype == np.uint8
                and sample.shape == (1, 8, 64, 64) and sample.dtype == np.uint8, "Bad court output")
        np.testing.assert_array_equal(sample[:, 7], pixels[:1], strict=True)
        V.check_candidates(dict(Discs_loss=cost[None], Discs_pixels=pixels[None], Discs_sample=sample[None]),
                           {"Discs": (ii, error[None], expected[None])}, "Court_"+token[:12])
        decoded["Breakout"] = (cost.sum(1), J.detect(pixels, targets, {}))
        return decoded

    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        decoded = dict(zip(private, pool.map(check, private), strict=True))
    return {key: [decoded[k] for k in names] for key, names in views.items()}


def pretraining(relative, old, targets):
    folder = relative/"Cede"
    require(A.digest(folder/"score_0.json") == OPENING, "Different pre-court baseline")
    expected = json.loads((folder/"score_0.json").read_text())["Key"]
    route = old["Breakout_route"][0]
    result = np.empty((1024, 2, 3), bool)
    with np.load(folder/"0.npz") as f:
        for j, values in enumerate(f["values"]):
            match = route == j
            if match.any():
                with np.load(relative/"forecasts"/f"{Q.fingerprint(values)}.npz") as p:
                    result[match] = J.detect(p["Breakout_pixels"], targets, {})[match]
    require((route < 3).all() and all(expected[k] == v for k, v in Q.court_counts(result).items()),
            "Opening detection mismatch")
    return result


def reduced(slots, key, keep, copied, opening):
    """Use the identical eligible subset for every predictor, copying and the old baseline."""
    outputs = np.stack([x["Breakout"][1] for x in slots])
    auto = np.stack([x["Breakout"][0] for x in slots]).argmin(0)
    choices = dict(Key=key["Breakout"], Auto=auto)
    for j, name in enumerate(Q.FORCED[:len(slots)]):
        choices[name] = np.full(len(auto), j, int)
    rows = dict(Copy=Q.court_counts(copied[keep]), Opening=Q.court_counts(opening[keep]))
    ii = np.flatnonzero(keep)
    for name, ids in choices.items():
        rows[name] = Q.court_counts(outputs[ids[keep], ii])
    return rows


def grade(row, pct):
    paddle = J.rate(row["Key"], "paddle")
    ball = J.rate(row["Key"], "ball")
    six = (pct["joint"] >= 50 and min(pct["D"], pct["E"]) >= 65
           and pct["Discs"] >= 40 and paddle >= 45)
    failed = Y.floors(pct)
    if paddle < 70:
        failed.append("paddle")
    row.update(paddle=paddle, ball=ball, above_copy=ball-J.rate(row["Copy"], "ball"),
               above_opening=ball-J.rate(row["Opening"], "ball"), failed=failed,
               passed=not failed, screen=six)
    row["ball_passed"] = min(row["above_copy"], row["above_opening"]) >= 2


def decision(rows):
    late = [int(t) for t in rows if int(t) >= 24000]
    failed = [t for t in late if not rows[str(t)]["passed"]]
    ball_failed = [t for t in late if not rows[str(t)]["ball_passed"]]
    sustained = len(late) == 7 and not failed
    return dict(proceed=rows["6000"]["screen"], failed=failed, ball_failed=ball_failed,
                advance=sustained, full=sustained and not ball_failed)


def readings(folder, relative, ticks, record, views, truth, copied, opening, keep):
    branches = []
    for j, prefix in enumerate(("", "permanent_")):
        rows = {}
        for i, t in enumerate(ticks):
            key = {w: record[w+"_route"][i] for w in WORLDS}
            slots = views[j, t]
            row = rows[str(t)] = C.scores(slots, key, truth, Q.court_counts(copied))
            require(row == json.loads((folder/f"{prefix}score_{t}.json").read_text()),
                    f"Different {prefix}scores at {t}")
            if not t and not j:
                require(row == json.loads((relative/"Cede"/"score_48000.json").read_text()),
                        "Last active vm337 predictor was lost")
            row["Opening"] = Q.court_counts(opening)
            row["excluded"] = reduced(slots, key, keep, copied, opening)
            for part in (row, row["excluded"]):
                grade(part, row["Key"]["pct"])
        branches.append(rows)
    return branches


def transition_summary(before, record, labels):
    """Count mixed windows against their incoming world. Permanent credit follows the source."""
    seen = len(record["writes"])
    labels = labels[:seen]
    writes, raw = record["writes"], record["chosen"]
    actual = writes < 3
    status = H.ledger(np.r_[before, writes], 3)["status"][len(before):]
    np.testing.assert_array_equal(status != H.SKIP, actual)
    onset = np.arange(seen) % PERIOD
    pure = onset >= 31
    segments = np.arange(seen)//PERIOD
    current = labels[::PERIOD]
    incoming = np.r_[np.uint8(4), current[:-1]]
    sources = incoming[segments]
    accepted = raw != Q.REFUSE
    correct = raw == KEY[labels]
    wrong_key = accepted & ~correct
    wrong_slot = actual & (writes != SLOT[labels])

    def count(mask):
        def n(test):
            return int((mask & test).sum())
        return dict(total=int(mask.sum()), accepted=n(accepted), refused=n(~accepted), correct=n(correct),
                    previous=n(raw == KEY[sources]), wrong_key=n(wrong_key), wrong_write=n(wrong_slot),
                    wrong_committed=n(wrong_slot & (status == H.STORED)), rescued=n(record["rescued"]),
                    writes=n(actual), slots=np.bincount(writes[mask & actual], minlength=3).tolist(),
                    **H.counts(status[mask]))

    def block(mask):
        return dict(mixed=count(mask & ~pure), pure=count(mask & pure))

    visits = []
    for j, (a, b) in enumerate(zip(incoming, current, strict=True)):
        lo, hi = j*PERIOD, min((j+1)*PERIOD, seen)
        match = np.convolve(correct[lo:hi].astype(int), np.ones(8, int), mode="valid") == 8
        delay = int(np.argmax(match)) if match.any() else None
        visits.append(dict(source=WORLDS[a], world=WORLDS[b], start=lo+1, end=hi,
                           lag=delay, **block(segments == j)))
    directions = {}
    for a, name in enumerate(WORLDS):
        directions[name] = {}
        for b, other in enumerate(WORLDS):
            if a != b:
                select = (incoming == a) & (current == b)
                lags = [visits[j]["lag"] for j in np.flatnonzero(select)]
                directions[name][other] = dict(visits=len(lags), lags=lags, **block(select[segments]))
    coverage = {name: count(pure & (labels == j)) for j, name in enumerate(WORLDS)}
    old = H.ledger(before, 3)["status"] == H.LIVE
    fate = H.ledger(np.r_[before, writes], 3)["status"][:len(before)][old]
    return dict(visits=visits, directions=directions, coverage=coverage, inherited_tail=H.counts(fate),
                pure=count(pure), mixed=count(~pure), **H.counts(status))


def finish(rows, permanent, saved, before, record, labels, ticks):
    verdicts = []
    for readings, history in zip((rows, permanent), saved[:2], strict=True):
        for t in ticks:
            row = readings[str(t)]
            row.update(A.changes(history[t], history[0]))
            writes = record["writes"][:t]
            plan = H.ledger(np.r_[before, writes], 3)
            row.update(H.counts(plan["status"][len(before):]), active=plan["active"], run=plan["run"],
                       writes=np.bincount(writes, minlength=4).tolist())
        normal = decision(readings)
        excluded = decision({t: r["excluded"] for t, r in readings.items()})
        verdicts.append(dict(**normal, excluded=excluded))
    result = dict(rows=rows, permanent=permanent, live_decision=verdicts[0], permanent_decision=verdicts[1],
                  writes=rows[str(ticks[-1])]["writes"], **transition_summary(before, record, labels))
    for key in ("proceed", "advance", "full"):
        result[key] = verdicts[0][key] and verdicts[0]["excluded"][key]
    return result


def audit(out, relative, vision, discs, letter, parent, cal, workers, replay):
    require(workers > 0, "Invalid CPU pool")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    folder = out/"Cede"
    with np.load(folder/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, LENGTH), "Unexpected horizon")
    ticks = tuple(t for t in L.SAVES if t <= end)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    reference = base["weights"].numpy()[ids], base["moments"].numpy()[:, ids], np.int64(base["updates"])
    old, before, hashes, opening = inherit(relative, ids)
    movie, labels = recording(out, relative)
    watched, targets = court_questions()
    matches = duplicates(movie, questions(watched))
    require(all(not matches[w] for w in WORLDS[:-1]), "Unexpected overlap with another open world")
    keep = np.ones(1024, bool)
    for pair in matches["Breakout"]:
        keep[pair["row"]] = False
    print("Verified circuit and previous histories. Open repetitions", matches, flush=True)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    clips, losses = I.observations(out, movie, np.full(60, PERIOD), model, workers)
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Wrong calibration")
    flags = losses[:end].sum(1) > bounds["thresholds"]["Maximum"]
    record = R.route(A.features(clips[:end+28], end), flags, old, int(before[-1]), "Cede", ticks)
    require(not any(record[k].any() for k in ("requests", "held", "cede")), "Unexpected reallocation")
    require((record["mapping"] == [3, 0, 1, 2]).all(), "Changed ownership")
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    cases, histories, etruth = B.questions(parent, model)
    court = watched[:, :24].copy()
    cases["Breakout"] = np.concatenate([S.lag(model.codes(torch.from_numpy(x)).detach().numpy())
                                       for x in np.split(court, 16)])
    for name, digest, w in (("letter_keys.npy", C.D.LETTER_KEYS, "E"),
                             ("breakout_keys.npy", C.COURT_KEYS, "Breakout")):
        require(A.digest(relative/name) == A.digest(out/name) == digest, "Changed extra keys")
        np.testing.assert_allclose(cases[w], np.load(out/name), rtol=1.e-10, atol=1.e-10, strict=True)
    R.lookup(record, cases)
    for w in WORLDS:
        np.testing.assert_array_equal(record[w+"_route"][0], old[w+"_route"][-1], strict=True)
    costs, device = trace(folder, relative, source, ticks, movie, record)
    writes = record["writes"]
    joined = C.joined_blocks(folder, before, hashes, writes)
    saved = snapshots(folder, ticks, ids, opening, before, writes, joined)
    print("Verified all proposals, inherited tail, clocks, snapshots and stored promotions", flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
        C.replay_prefix(codec, net, base, ids, reference, before, opening, movie, writes,
                        costs, saved, joined, None)
        print("Independent replay of first 1000 ticks verified", flush=True)
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth["E"] = etruth
    copied = J.detect(court[:, -1].copy(), targets, {})
    pre = pretraining(relative, old, targets)
    views = forecasts(out, relative, saved, reference[0], model, base, ids, histories, court, targets, workers)
    rows, slow = readings(folder, relative, ticks, record, views, truth, copied, pre, keep)
    result = finish(rows, slow, saved, before, record, labels, ticks)
    require(end == 6000 or result["proceed"], "Extended after failed gate")
    report = dict(arms={"Cede": result}, end=end, device=device, block=H.BLOCK, overlap=matches,
                  proceed=result["proceed"], advance=result["advance"], full=result["full"])
    archive(out/"summary.json", report, False)
    print("Mixed commits and active, permanent decisions", result["mixed"]["committed"],
          result["live_decision"], result["permanent_decision"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "relative", "vision", "discs", "letter", "parent", "cal"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    audit(**vars(parser.parse_args()))
