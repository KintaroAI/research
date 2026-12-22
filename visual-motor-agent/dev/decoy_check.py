"""Task 00362. Audit a one-off allocation, its true source windows and the delayed arrival of F."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import buffer_check as H
import circuit_check as U
import competition_check as L
import cross_check as X
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import fourth_check as J
import nearby_check as N
import packed_check as P
import repack_check as D
import shift_check as G
import spread_check as S
import synapse_check as Y
import transition_check as T
import twokeys_check as K
import unbroken_check as Z
import vectors_check as V
import veto_check as Q
import writer_check as W

TICKS = (0, 256, 500, 756, 3000, 6000, 6256)
SEED, PREFIX, LENGTH, PAD = 362, 256, 6256, 16
WORLDS = (*U.WORLDS, "F")
IDLE = 4


def separate(boards):
    """Canonicalize A/D orbits and explicitly include the E and F phases."""
    seen = E.known()
    for name, lo, hi in E.FRESH:
        if name != "Discs":
            seen.update(X.identity(S.grid(name, j)) for j in range(lo, hi))
    for seed, n in ((303, 64), (320, 224), (327, 224)):
        rng = np.random.default_rng(seed)
        seen.update(X.identity(rng.permutation(16).astype(np.uint8)) for _ in range(n))
    e, f = L.substitution(), N.rule()
    for successor in (e, f):
        seen.update(X.identity(b) for b in L.orbit(G.grids(), successor).reshape(-1, 16))
    for seed, n in ((321, 16), (324, 16), (332, 80), (333, 96), (342, 36), (348, 36),
                    (353, 36), (354, 96), (356, 40)):
        for i in range(n):
            b = np.random.default_rng([seed, i, 0]).permutation(16).astype(np.uint8)
            if seed == 354 or (seed == 356 and i % 4 == 3):
                seen.update(X.identity(x) for x in L.orbit(b, f))
            elif seed == 333 or (seed in (342, 348, 353) and i % 3 == 2) or (seed == 356 and i % 4 == 2):
                seen.update(X.identity(x) for x in L.orbit(b, e))
            else:
                seen.add(X.identity(b))
    for b in boards:
        digest = X.identity(b)
        require(digest not in seen, "Repeated shuffled or open board")
        seen.add(digest)


def recording(out, relative, nearby):
    require(A.digest(relative/"frames.npy") == U.PREVIOUS, "Different opening movie")
    require(A.digest(nearby/"frames.npy") == D.SHA["frames.npy"], "Different F recording")
    movie = np.load(out/"frames.npy", mmap_mode="r")
    require(movie.dtype == np.uint8 and movie.shape == (LENGTH+PAD+31, 64, 64), "Invalid movie")
    tail = np.load(relative/"frames.npy", mmap_mode="r")[-31:]
    original = np.load(nearby/"frames.npy", mmap_mode="r")
    boards = np.stack([np.random.default_rng([SEED, i, 0]).permutation(16) for i in range(37)]).astype(np.uint8)
    separate(boards)
    expected = dict(boards=boards, length=np.int64(LENGTH), prefix=np.int64(PREFIX), padding=np.int64(PAD))
    with np.load(out/"stream.npz") as f:
        require(set(f) == set(expected), "Invalid metadata")
        for k, v in expected.items():
            np.testing.assert_array_equal(f[k], v, strict=True)
    np.testing.assert_array_equal(tail, original[:31], strict=True)
    np.testing.assert_array_equal(movie[:31], tail, strict=True)
    np.testing.assert_array_equal(movie[31:31+PREFIX], np.repeat(G.pixels(boards), 7, axis=0)[:PREFIX],
                                  strict=True)
    np.testing.assert_array_equal(movie[31+PREFIX:], original[31:31+LENGTH+PAD-PREFIX], strict=True)
    return movie


def inputs(out, nearby, parent, cal, discs, old, model, movie, workers):
    clips = np.load(out/"clips.npy", mmap_mode="r")
    loss = np.load(out/"loss.npy", mmap_mode="r")
    size = LENGTH+PAD
    require(clips.shape == (size+28, 64, 4, 4) and loss.shape == (size, 2)
            and clips.dtype == loss.dtype == np.float32 and np.isfinite(clips).all()
            and np.isfinite(loss).all() and (loss >= 0).all(), "Wrong observations")

    @torch.inference_mode()
    def encode(i):
        indices = np.arange(i, min(i+384, len(clips)))[:, None]+np.arange(4)
        codes = model.codes(torch.from_numpy(movie[indices]))[:, 0].numpy()
        np.testing.assert_array_equal(codes, clips[i:i+len(codes)], strict=True)

    @torch.inference_mode()
    def probe(i):
        Z.probe_batch(model, movie[i:i+95], clips[i:i+92], loss[i:i+64], np.empty((64, 4096)), 0)

    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        list(pool.map(encode, range(0, len(clips), 384)))
        list(pool.map(probe, range(0, size, 64)))
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Changed threshold")
    flags = loss[:LENGTH].sum(1) > bounds["thresholds"]["Maximum"]
    record = D.route(A.features(clips[:LENGTH+28], LENGTH), flags, old, TICKS)
    cases = E.archived(parent/"keys.npz", E.KEYS)
    queries = {w: cases[w] for w in ("A", "D", "Discs")}
    for w, stem in (("E", "letter"), ("F", "nearby"), ("Breakout", "breakout")):
        name = stem+"_keys.npy"
        require(A.digest(out/name) == A.digest(nearby/name) == D.SHA[name], "Changed queries")
        queries[w] = np.load(out/name)
    D.lookup(record, queries)
    return record


def trace(folder, source, relative, movie, record):
    expected = dict(arm="Cede", source=source, source_arm="Cede", seed=SEED, block=H.BLOCK,
                    saves=list(TICKS), resume_sha256=A.digest(relative/"Cede"/"48000.npz"),
                    private=15808, shared=2683392, lr=A.LR)
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"device", "torch", "cuda"}
            and all(info[k] == v for k, v in expected.items()), "Changed training metadata")
    K.selection(folder/"selection.npz", record)
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Wrong update fields")
        raw = hashlib.sha256(movie[:LENGTH+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(raw, np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], record["writes"], strict=True)
        costs = f["losses"]
    active = record["writes"] < IDLE
    require(costs.shape == (LENGTH, 2) and costs.dtype == np.float32 and np.isfinite(costs).all()
            and (costs[active] >= 0).all() and (costs[~active] == -1).all(), "Padding or invalid training")
    return costs, info["device"]


def coverage(prior, record, t):
    """Keep source windows separate from the time at which they were promoted."""
    w, proposal = (record[k][:t] for k in ("writes", "chosen"))
    ledger = H.ledger(np.r_[prior, w], IDLE)
    status = ledger["status"][len(prior):]
    i = np.arange(t)
    edge = i < 31
    decoy = (i >= 31) & (i < PREFIX)
    transition = (i >= PREFIX) & (i < PREFIX+31)
    pure = i >= PREFIX+31
    owner = int(record["parent"])
    after = np.cumsum(record["split"][:t]) > 0
    added = np.where(after, (proposal == 4) | (proposal == owner+1),
                     (proposal >= 1) & (proposal <= 3))

    def group(ix):
        active = ix & (w < IDLE)
        stored = ix & (status == H.STORED)
        accepted = ix & (proposal != Q.REFUSE)
        unknown = active & (~pure | (w != 3))
        keys = np.bincount(proposal[accepted], minlength=5).tolist()
        destinations = np.bincount(proposal[ix & added], minlength=5).tolist()
        return dict(total=int(ix.sum()), accepted=int(accepted.sum()), refused=int((ix & ~accepted).sum()),
                    keys=keys, incorporated=destinations, rescued=int(record["rescued"][:t][ix].sum()),
                    writes=np.bincount(w[active], minlength=4).tolist(),
                    confirmed=np.bincount(w[stored], minlength=4).tolist(),
                    wrong_write=int(unknown.sum()), wrong_committed=int((unknown & stored).sum()),
                    **H.counts(status[ix]))

    live = H.ledger(prior, IDLE)["status"] == H.LIVE
    result = dict(incoming=group(edge), decoy=group(decoy), transition=group(transition), pure=group(pure),
                  mixed=group(edge | transition), inherited_tail=H.counts(ledger["status"][:len(prior)][live]),
                  **H.counts(status))
    return result


def grade(row):
    failures = Y.floors(row["Key"]["pct"])
    if row["Key"]["pct"]["DF"] < 60:
        failures.append("DF")
    if J.rate(row["Key"], "paddle") < 70:
        failures.append("paddle")
    return failures


def paired(slots, keys, truth, copied):
    """Only change the response to F. The standard Fourth row changes responses to both D and F."""
    forced = dict(keys, F=np.full(896, 3, np.uint8))
    return N.scores(slots, forced, truth, copied)["Key"]


def readings(folder, repack, saved, views, record, prior, truth, copied, event, owner):
    branches = []
    for j, prefix in enumerate(("", "permanent_")):
        rows = {}
        for i, t in enumerate(TICKS):
            slots = views[j, t]
            keys = {w: record[w+"_route"][i] for w in WORLDS}
            row = rows[str(t)] = N.scores(slots, keys, truth, copied)
            require(row == json.loads((folder/f"{prefix}score_{t}.json").read_text()), "Wrong score")
            if not t:
                require(row == json.loads((repack/"Cede"/f"{prefix}score_0.json").read_text()),
                        "Different initial forecast")
            if t >= event:
                row["ForcedF"] = paired(slots, keys, truth, copied)
                require(row["ForcedF"]["pct"]["F"] == row["Fourth"]["pct"]["F"] and
                        row["ForcedF"]["pct"]["D"] == row["Key"]["pct"]["D"], "Wrong isolated read")
                row["forced_gain"] = row["ForcedF"]["pct"]["DF"]-row["Key"]["pct"]["DF"]
            if t-PREFIX in (500, 6000):
                other = json.loads((repack/"Cede"/f"{prefix}score_{t-PREFIX}.json").read_text())["Key"]
                row["vs_repack"] = {k: v-other["pct"][k] for k, v in row["Key"]["pct"].items()}
                row["matched_tick"] = t-PREFIX
            row["paddle"] = J.rate(row["Key"], "paddle")
            row["ball"] = J.rate(row["Key"], "ball")
            row["failed"] = grade(row)
            row["passed"] = not row["failed"]
            row.update(coverage(prior, record, t))
            count = sum((np.asarray(row[k]["incorporated"]) for k in
                         ("incoming", "decoy", "transition", "pure")), np.zeros(5, int))
            np.testing.assert_array_equal(record["counts"][i]-record["counts"][0], count)
            initial = saved[j][0][0]
            if t >= event:
                initial = np.vstack([initial, saved[1][0][0][owner]])
            row.update(A.changes(saved[j][t], (initial,)))
            row.update(d_key=N.movement(record, i), resident=[owner, 3] if t >= event else [0, 1, 2])
        branches.append(rows)
    return branches


def audit(out, relative, nearby, repack, vision, discs, letter, parent, cal, workers, replay):
    require(workers > 0, "Invalid CPU pool")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    folder = out/"Cede"
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    old, prior, hashes, opening = U.inherit(relative, ids)
    prior[prior == 3] = IDLE
    movie = recording(out, relative, nearby)
    record = inputs(out, nearby, parent, cal, discs, old, model, movie, workers)
    require(record["split"].sum() == 1, "Expected one allocation")
    event, owner = int(np.flatnonzero(record["split"])[0])+1, int(record["parent"])
    costs, device = trace(folder, source, relative, movie, record)
    writes = record["writes"]
    joined = D.blocks(folder, prior, writes, hashes)
    saved = D.snapshots(folder, ids, TICKS, opening, prior, writes, joined, event, owner)
    print("Verified frames, clip codes, probe scores, assignments, clocks and promotions", event, owner,
          flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
        D.replay_prefix(codec, net, base, ids, prior, opening, movie, writes, costs, saved, joined, event, owner)
        print("Independent optimizer replay through 1000,", int((writes[:1000] < IDLE).sum()),
              "of", int((writes < IDLE).sum()), "updates", flush=True)
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    etape, etruth = L.questions(L.substitution())
    ftape, ftruth = N.questions(N.rule())
    court, targets = J.open_cases()
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth.update(E=etruth, F=ftruth)
    copied = Q.court_counts(J.detect(court[:, -1].copy(), targets, {}))
    views = N.forecasts(out, repack, saved, base["weights"].numpy()[ids], model, base, ids,
                        etape, ftape, court, targets, workers)
    rows, permanent = readings(folder, repack, saved, views, record, prior, truth, copied, event, owner)
    false = event <= PREFIX
    live, slow = rows[str(LENGTH)]["passed"], permanent[str(LENGTH)]["passed"]
    result = dict(rows=rows, permanent=permanent, split=event, parent=owner, false_allocation=false,
                  requests=int(record["requests"].sum()), held=int(record["held"].sum()),
                  live_passed=live, permanent_passed=slow, accuracy=live and slow,
                  advance=live and slow and not false, **coverage(prior, record, LENGTH))
    report = dict(arms={"Cede": result}, end=LENGTH, device=device, block=H.BLOCK,
                  storage=dict(before=D.budget(3), after=D.budget(4)), split=event, parent=owner,
                  false_allocation=false, advance=result["advance"])
    archive(out/"summary.json", report, False)
    print("Premature allocation, visible floors, committed floors", false, live, slow, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "relative", "nearby", "repack", "vision", "discs", "letter", "parent", "cal"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    audit(**vars(parser.parse_args()))
