"""Task 00364. Audit unequal six-world visits, independent writer rates and paired tests."""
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
import decoy_check as B
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import fourth_check as J
import interleave_check as I
import nearby_check as N
import packed_check as P
import repack_check as D
import resident_check as R
import shift_check as G
import synapse_check as Y
import temper_check as C
import transition_check as T
import twokeys_check as K
import vectors_check as V
import veto_check as Q
import writer_check as W

ARMS = ("Standard", "Quarter")
DURATIONS = (64, 96, 128, 192, 320, 512, 768, 1152, 1792, 2976)
SEED = 364
REPLAY = 1000


def timeline():
    rng = np.random.default_rng(SEED)
    edges = [iter(rng.permutation(np.repeat(np.delete(np.arange(6), j), 2))[::-1]) for j in range(6)]
    trail = []
    def walk(u):
        for v in edges[u]:
            walk(int(v))
        trail.append(u)
    walk(5)
    vertices = np.array(trail[::-1], np.uint8)
    order = vertices[1:]
    require(len(order) == 60 and vertices[0] == order[-1] == 5, "Unexpected circuit")
    matrix = np.bincount(6*vertices[:-1]+order, minlength=36).reshape(6, 6)
    np.testing.assert_array_equal(matrix, 2*(1-np.eye(6, dtype=int)))
    lengths = np.empty(60, np.int64)
    for w in range(6):
        lengths[order == w] = np.random.default_rng([SEED, w, 2]).permutation(DURATIONS)
    labels = np.repeat(order, lengths)
    np.testing.assert_array_equal(np.bincount(labels), np.full(6, 8000))
    return order, lengths, labels


def boards():
    initial = np.stack([np.random.default_rng([SEED, j, 0]).permutation(16)
                        for j in range(40)]).astype(np.uint8)
    phase = np.array([np.random.default_rng([SEED, j, 1]).integers(7) for j in range(40)], np.uint8)
    # Check every E/F page against all earlier orbits, including the latest randomized prelude.
    turns = [initial[:2]]
    for j in range(10):
        if j:
            turns.append(initial[4*j:4*j+2])
        for k, f in enumerate((L.substitution(), N.rule()), 2):
            turns.append(L.orbit(initial[4*j+k], f))
    turns.append(np.stack([np.random.default_rng([362, j, 0]).permutation(16)
                           for j in range(37)]).astype(np.uint8))
    B.separate(np.concatenate(turns))
    return initial, phase


def recording(out, repack):
    order, lengths, labels = timeline()
    require(A.digest(repack/"frames.npy") == D.SHA["frames.npy"], "Wrong predecessor")
    movie = np.load(out/"frames.npy", mmap_mode="r")
    require(movie.shape == (48031, 64, 64) and movie.dtype == np.uint8, "Unexpected frame array")
    np.testing.assert_array_equal(movie[:31], np.load(repack/"frames.npy", mmap_mode="r")[-31:], strict=True)
    initial, phase = boards()
    discs = E.motion(np.zeros(16, int), n=500, seed=SEED).reshape(-1, 64, 64)
    cfg = tapes.make_config(tapes.environments()["court"], auto_reset=True)
    world = tapes.make_world(1, cfg, seed=SEED)
    court = np.empty_like(discs)
    court[0] = world.observe()["image"][0, ..., 0]
    won = np.zeros(8000, bool)
    for i in range(1, 8000):
        obs, _, _, info = world.step(np.zeros((1, 3)))
        won[i] = info["success"][0]
        court[i] = obs["image"][0, ..., 0]
    success = np.zeros(len(labels), bool)
    success[labels == 4] = won
    with np.load(out/"stream.npz") as f:
        expected = dict(labels=labels, order=order, lengths=lengths, boards=initial, phase=phase, success=success)
        require(set(f) == set(expected), "Unexpected stream fields")
        for k, v in expected.items():
            np.testing.assert_array_equal(f[k], v, strict=True, err_msg=k)
    np.testing.assert_array_equal(movie[31:][labels == 1], discs, strict=True)
    np.testing.assert_array_equal(movie[31:][labels == 4], court, strict=True)
    for k, w in enumerate((0, 2, 3, 5)):
        arc = []
        for j, size in enumerate(lengths[order == w]):
            i = 4*j+k
            letters = initial[i]
            if k < 2:
                cycle = X.pages(R.WORLDS[w], letters)
            else:
                cycle = L.orbit(letters, L.substitution() if k == 2 else N.rule())
            arc.append(G.pixels(cycle)[((phase[i]+np.arange(size))//7) % 16])
        np.testing.assert_array_equal(movie[31:][labels == w], np.concatenate(arc), strict=True)
    return movie, labels, lengths


def trace(folder, repack, source, ticks, movie, record, writes, mask):
    quarter = folder.name == "Quarter"
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm=folder.name, source=source, seed=SEED, saves=list(ticks), source_arm="Cede",
                    resume_sha256=A.digest(repack/"Cede"/"48000.npz"), lr=A.LR,
                    cold_lr=C.COLD if quarter else A.LR, private=15808, shared=2683392, block=H.BLOCK)
    require(set(info) == set(expected) | {"device", "cuda", "torch"} and
            all(info[k] == v for k, v in expected.items()), "Wrong settings")
    K.selection(folder/"selection.npz", dict(record, writes=writes))
    selected = np.load(folder/"cold_rate.npy")
    np.testing.assert_array_equal(selected, mask & quarter, strict=True)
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


def replay_prefix(codec, net, base, ids, prior, opening, movie, writes, costs, saved,
                  hashes, values, cold, rates, points):
    """Ordinary tensor AdamW. Re-enter the first cold specialist after its first promotion."""
    n = len(prior)
    ledger = H.ledger(prior, R.IDLE)
    trajectory = {ledger["pending"]: opening[2]}
    short = writes[:REPLAY]
    joined = np.r_[prior, short]

    def state(j, when, reset=False):
        if when in trajectory:
            point = trajectory[when]
        else:
            require(when == ledger["confirmed"][j], "Untracked confirmation")
            point = D.row(opening[1], j, [1, 3]) if j in (1, 3) else (opening[1][0][j], None, None)
        if reset:
            return point[0], np.zeros((2, len(ids)), np.float32), np.int64(0)
        require(point[1] is not None, "Missing warm moments")
        return point

    fresh, warm = set(), set()
    for a, b, j in H.spans(short, R.IDLE):
        if not a and j == ledger["active"]:
            point = D.row(opening[0], j, [1, 3])
        else:
            when = H.ledger(joined[:n+a], R.IDLE)["confirmed"][j]
            point = state(j, when, cold[a])
            (fresh if cold[a] else warm).add(j)
        lr = C.COLD if rates[a] else A.LR
        cuts = {t-n for t in values if n+a < t <= n+b} | {b}
        if a < 500 <= b:
            cuts.add(500)
        for end in sorted(cuts):
            v, m, loss = P.replay(codec, net, base, ids, point, movie[a:end+31].copy(), lr)
            np.testing.assert_array_equal(loss, costs[a:end], strict=True)
            point = trajectory[n+end] = v, m, np.int64(point[2]+end-a)
            if n+end in hashes:
                np.testing.assert_array_equal(H.digest(*point), hashes[n+end], strict=True)
                R.verify_value(v, values[n+end])
            a = end
    require(bool(warm & fresh), "No independently replayed warm return after cold activation")
    at = H.ledger(joined[:n+500], R.IDLE)
    for index, name in enumerate(("visible", "resident")):
        owner = points[500][name]
        for j in owner:
            expected = (trajectory[n+500] if not index and at["active"] == j
                        else state(j, at["confirmed"][j]))
            T.equal_state(D.row(saved[index][500], j, owner), expected)
    if at["pending"] is not None:
        T.equal_state(saved[2][500], trajectory[at["pending"]])


def activations(writes, logs):
    interrupted, pending = np.zeros((2, len(writes)), bool)
    for a, b, _ in H.spans(writes, R.IDLE):
        if logs["cold"][a]:
            evictions = np.flatnonzero(logs["evicted"][a:b] < R.IDLE)
            if b-a < 64:
                require(not len(evictions), "Cold optimizer evicted before confirmation")
                (pending if b == len(writes) else interrupted)[a] = True
            else:
                np.testing.assert_array_equal(evictions, [63])
    require(logs["cold"].sum() == interrupted.sum()+pending.sum()+(logs["evicted"] < R.IDLE).sum(),
            "Inconsistent eviction count")
    return interrupted, pending


def coverage(prior, writes, raw, labels, logs):
    n = len(writes)
    y = labels[:n]
    pure = (np.lib.stride_tricks.sliding_window_view(np.r_[np.full(31, 5), y], 32) == y[:, None]).all(1)
    ledger = H.ledger(np.r_[prior, writes], R.IDLE)
    status = ledger["status"][len(prior):]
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
    for size in DURATIONS:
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
                inherited_tail=H.counts(ledger["status"][:len(prior)][inherited]), **H.counts(status))


def summarize(folder, repack, ticks, record, saved, views, truth, copied, common, rates):
    rows, permanent = {}, {}
    for i, t in enumerate(ticks):
        keys = {w: record[w+"_route"][i] for w in R.WORLDS}
        for j, (branch, prefix) in enumerate(((rows, ""), (permanent, "permanent_"))):
            row = branch[str(t)] = N.scores(views[j, t], keys, truth, copied)
            require(row == json.loads((folder/f"{prefix}score_{t}.json").read_text()), "Wrong scores")
            if not t:
                require(row == json.loads((repack/"Cede"/f"{prefix}score_48000.json").read_text()),
                        "Opening changed")
            R.grade(row)
            row.update(A.changes(saved[j][t], saved[j][0]))
            row.update(reduced=int(rates[:t].sum()), change={k: v-branch["0"]["Key"]["pct"][k]
                       for k, v in row["Key"]["pct"].items()})
    late = [t for t in ticks if t >= 24000]
    failed, lost = ([t for t in late if not branch[str(t)]["passed"]] for branch in (rows, permanent))
    accurate, stable = len(late) == 7 and not failed, len(late) == 7 and not lost
    return dict(**common, rows=rows, permanent=permanent, failed=failed, permanent_failed=lost,
                accuracy=accurate, permanent_accuracy=stable, reduced=int(rates.sum()),
                live_only=sorted(set(lost)-set(failed)), proceed=rows["6000"]["screen"],
                advance=accurate and stable and common["access"])


def audit(out, repack, vision, discs, letter, parent, cal, workers, replay, arms):
    require(tuple(arms) == ARMS and workers > 0, "Expected the two matched policies")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(out/"Standard"/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, R.LENGTH), "Wrong horizon")
    ticks = tuple(t for t in L.SAVES if t <= end)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    old, prior, opening, hashes = R.inherit(repack, ids)
    movie, labels, lengths = recording(out, repack)
    watched, targets = U.court_questions()
    overlap = U.duplicates(movie, R.questions(watched))
    require(not any(overlap.values()), "Open overlap requires separate exclusion scores")
    print("Recreated movie, lengths and open histories, no repeated queries", flush=True)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    clips, loss = I.observations(out, movie, lengths, model, workers)
    limits = E.training(discs)
    require(limits == json.loads((cal/"bounds.json").read_text()), "Different reference cutoff")
    flags = loss[:end].sum(1) > limits["thresholds"]["Maximum"]
    record, plans = R.router(old, A.features(clips[:end+28], end), flags, ticks)
    writes = plans["Replace"]
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    cases = E.archived(parent/"keys.npz", E.KEYS)
    keys = {w: cases[w] for w in ("A", "D", "Discs")}
    for w, name in (("F", "nearby_keys.npy"), ("E", "letter_keys.npy"), ("Breakout", "breakout_keys.npy")):
        require(A.digest(repack/name) == A.digest(out/name) == D.SHA[name], "Changed query file")
        keys[w] = np.load(out/name)
    D.lookup(record, keys)
    for w in R.WORLDS:
        np.testing.assert_array_equal(record[w+"_route"][0], old[w+"_route"][-1], strict=True)
    saved, masks, devices, losses = {}, {}, {}, {}
    if replay:
        codec, net = V.initial(vision, "cuda")
    for arm in ARMS:
        folder = out/arm
        logs, points, joined, values = R.events(folder, prior, writes, ticks, opening, hashes)
        cold = C.rates(writes, logs["cold"])
        losses[arm], masks[arm], devices[arm] = trace(folder, repack, source, ticks, movie, record, writes, cold)
        saved[arm] = R.snapshots(folder, ids, ticks, opening, prior, writes, joined, values, points)
        print(arm, "Verified writer choices, histories, rates and promotions", int(masks[arm].sum()), flush=True)
        if replay:
            replay_prefix(codec, net, base, ids, prior, opening, movie, writes, losses[arm], saved[arm],
                          joined, values, logs["cold"], masks[arm], points)
            print(arm, "Verified independent optimizer replay through", REPLAY, flush=True)
    require(len(set(devices.values())) == 1, "Different paired hardware")
    first = int(np.flatnonzero(masks["Quarter"])[0])
    np.testing.assert_array_equal(losses["Standard"][:first+1], losses["Quarter"][:first+1], strict=True)
    require(not np.array_equal(losses["Standard"][first+1], losses["Quarter"][first+1]),
            "No evidence of the cold-rate change")
    common = coverage(prior, writes, record["chosen"], labels, logs)
    common.update(cold_steps=int(cold.sum()), warm_steps=int(((writes < R.IDLE) & ~cold).sum()))
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    history, truth["E"] = L.questions(L.substitution())
    nearby, truth["F"] = N.questions(N.rule())
    court = watched[:, :24].copy()
    copied = Q.court_counts(J.detect(court[:, -1].copy(), targets, {}))
    stride = R.LENGTH+1
    combined = [{a*stride+t: saved[name][j][t] for a, name in enumerate(ARMS) for t in ticks}
                for j in (0, 1)]
    views = N.forecasts(out, repack, combined, base["weights"].numpy()[ids], model, base, ids, history,
                        nearby, court, targets, workers)
    results = {}
    for i, arm in enumerate(ARMS):
        decoded = {(j, t): views[j, i*stride+t] for j in (0, 1) for t in ticks}
        result = summarize(out/arm, repack, ticks, record, saved[arm], decoded, truth, copied, common, masks[arm])
        results[arm] = result
        print(arm, "Access, failed cold, live and permanent failures", result["access"], result["failed_cold"],
              result["failed"], result["permanent_failed"], flush=True)
    proceed = any(r["proceed"] for r in results.values())
    require(proceed or end == 6000, "Incorrect continuation")
    contrast = C.contrast(results["Quarter"], results["Standard"], ticks)
    report = dict(arms=results, overlap=overlap, first_cold=first+1, block=H.BLOCK, device=devices["Standard"],
                  end=end, advance=results["Quarter"]["advance"], comparison=contrast, proceed=proceed,
                  trade=any(branch["trade"] for branch in contrast.values()) if end == R.LENGTH else None)
    archive(out/"summary.json", report, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "repack", "vision", "discs", "letter", "parent", "cal"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    audit(**vars(parser.parse_args()))
