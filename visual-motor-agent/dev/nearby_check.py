"""Task 00354. Audit a fixed three-successor disagreement in a full five-world bank."""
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
import cede_check as C
import circuit_check as U
import competition_check as L
import cross_check as X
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
import twokeys_check as K
import vectors_check as V
import veto_check as Q
import writer_check as W

SEED, PERIOD = 354, 500


def rule():
    # Rewire the three affected arrows only, independently of the generator's cycle swap.
    old = X.NEXT
    a, b = X.CYCLE[:2]
    predecessor = int(np.flatnonzero(old == a)[0])
    successor = old.copy()
    successor[predecessor], successor[b], successor[a] = b, a, old[b]
    require(np.count_nonzero(old != successor) == 3 and
            len(np.unique(L.orbit(np.arange(16, dtype=np.uint8), successor)[:, 0])) == 16,
            "Invalid neighboring rule")
    return successor


def questions(successor):
    current = G.grids()
    before = np.argsort(successor).astype(np.uint8)
    sequence = [current]
    for _ in range(4):
        sequence.insert(0, before[sequence[0]])
    held = np.repeat(np.stack(sequence, axis=1), 7, axis=1)
    histories = np.stack([held[:, 5+i:29+i] for i in range(7)])
    d, _, _, dt, _ = X.letters("D")
    np.testing.assert_array_equal(histories[:, :, -1], d[:, :, -1], strict=True)
    require((histories != d).any(axis=(2, 3)).all(), "Indistinguishable histories")
    target = successor[current]
    require(((target != dt).sum(-1) == 3).all(), "Expected three disagreements per board")
    return histories.reshape(896, 24, 16), np.tile(G.IDS[target], (7, 1))


def recording(out, relative, successor):
    require(A.digest(relative/"frames.npy") == U.PREVIOUS, "Wrong previous history")
    movie = np.load(out/"frames.npy", mmap_mode="r")
    require(movie.shape == (U.LENGTH+31, 64, 64) and movie.dtype == np.uint8, "Wrong movie")
    np.testing.assert_array_equal(movie[:31], np.load(relative/"frames.npy", mmap_mode="r")[-31:],
                                  strict=True)
    seen = E.known()
    for w, lo, hi in E.FRESH:
        if w != "Discs":
            seen.update(X.identity(S.grid(w, j)) for j in range(lo, hi))
    for seed, n in ((303, 64), (320, 224), (327, 224)):
        rng = np.random.default_rng(seed)
        seen.update(X.identity(rng.permutation(16).astype(np.uint8)) for _ in range(n))
    other = L.substitution()
    for trial in (successor, other):
        seen.update(X.identity(b) for b in L.orbit(G.grids(), trial).reshape(-1, 16))
    for seed, n in ((321, 16), (324, 16), (332, 80), (333, 96), (342, 36), (348, 36), (353, 36)):
        for i in range(n):
            b = np.random.default_rng([seed, i, 0]).permutation(16).astype(np.uint8)
            if seed == 333 or (seed in (342, 348, 353) and i % 3 == 2):
                seen.update(X.identity(x) for x in L.orbit(b, other))
            else:
                seen.add(X.identity(b))
    boards = np.empty((96, 16), np.uint8)
    phase = np.empty(96, np.uint8)
    for i in range(96):
        b = boards[i] = np.random.default_rng([SEED, i, 0]).permutation(16).astype(np.uint8)
        phase[i] = np.random.default_rng([SEED, i, 1]).integers(7)
        orbit = L.orbit(b, successor)
        for grid in orbit:
            k = X.identity(grid)
            require(k not in seen, "Prior or open board overlap")
            seen.add(k)
        frames = G.pixels(orbit)[((np.arange(PERIOD)+phase[i])//7) % 16]
        lo = 31+i*PERIOD
        np.testing.assert_array_equal(movie[lo:lo+PERIOD], frames, strict=True)
    with np.load(out/"stream.npz") as f:
        require(set(f) == {"boards", "phase"}, "Wrong board metadata")
        for k, v in dict(boards=boards, phase=phase).items():
            np.testing.assert_array_equal(f[k], v, strict=True)
    return movie


def lookup(record, queries):
    """Compute the previous cutoff read and relative read for each F history."""
    old, new = [], []
    for s, n, h, m in zip(*(record[k] for k in ("sums", "counts", "high", "mapping")), strict=True):
        s = s.astype(np.float64)
        norm = np.linalg.norm(s, axis=1)
        scores = queries @ s.T / norm
        j = scores.argmax(1)
        cutoff = np.where(n >= 32, np.maximum(.5, norm/n-.05), .5)
        weak = (2*h[j] > n[j]) & (scores.max(1) < cutoff[j])
        familiar = np.unique(m[2*h <= n])
        require(len(familiar) == 1, "Unexpected familiar slots")
        old.append(np.where(weak, familiar[0], m[j]))
        new.append(np.where(weak & ~R.contest(scores), familiar[0], m[j]))
    record["F_route"] = np.stack(new)
    record["original_F_route"] = np.stack(old)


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


def forecasts(out, relative, saved, reference, model, base, ids, histories, nearby, court, targets, workers):
    inputs = L.probes(model, histories)
    inputs["Breakout"] = J.probes(model, court)["Breakout"]
    with torch.inference_mode():
        index = inputs["E"][0]
        frames = torch.from_numpy(G.pixels(nearby[index]))
        inputs["F"] = (index, model.codes(frames[:, :16]), model.codes(frames[:, 16:]),
                       frames[:, 16:].double()/255, model.codes(frames))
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
                require(set(data) == set(prior) | {"F_loss", "F_pixels", "F_sample"}, "Bad prior fields")
                for k in prior:
                    np.testing.assert_array_equal(data[k], prior[k], strict=True)
        decoded = {}
        for name, count, rows, horizon, alias in (("Breakout", 1024, [0], 7, "Discs"),
                                                   ("F", 896, [0, 384], 6, "F")):
            ii, error, expected = cpu.pop(name)
            cost, pixels, sample = (data.pop(name+"_"+k) for k in ("loss", "pixels", "sample"))
            require(cost.shape == (count, 2) and cost.dtype == np.float32 and (cost >= 0).all()
                    and np.isfinite(cost).all() and pixels.shape == (count, 64, 64)
                    and pixels.dtype == np.uint8 and sample.shape == (len(rows), 8, 64, 64)
                    and sample.dtype == np.uint8, "Invalid additional forecast")
            np.testing.assert_array_equal(sample[:, horizon], pixels[rows], strict=True)
            checked = {alias+"_"+k: v[None] for k, v in zip(("loss", "pixels", "sample"),
                                                            (cost, pixels, sample), strict=True)}
            V.check_candidates(checked, {alias: (ii, error[None], expected[None])}, name+"_"+token[:12])
            hits = W.decode("F", pixels, {})[0] if name == "F" else J.detect(pixels, targets, {})
            decoded[name] = cost.sum(1), hits
        return decoded | Y.decode(data, cpu, token[:12])

    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        decoded = dict(zip(private, pool.map(check, private), strict=True))
    return {key: [decoded[k] for k in names] for key, names in views.items()}


def joint(d, f, truth):
    changed = truth["D"] != truth["F"]
    require(changed.shape == (896, 16) and (changed.sum(1) == 3).all(), "Unexpected conflict cells")
    old, new = d == truth["D"], f == truth["F"]
    n = int(changed.sum())
    paired = int((old & new & changed).sum())
    values = dict(F=100*(int(new.sum())/new.size), D_conflict=100*(int(old[changed].sum())/n),
                  F_conflict=100*(int(new[changed].sum())/n), DF=100*paired/n,
                  D_common=100*(int(old[~changed].sum())/(old.size-n)))
    return values, paired


def scores(slots, keys, truth, copied):
    result = C.scores(slots, keys, truth, copied)
    auto = {w: np.stack([s[w][0] for s in slots]).argmin(0) for w in ("D", "F")}
    choices = dict(Key=keys, Auto=auto)
    for j, name in enumerate(Q.FORCED[:len(slots)]):
        choices[name] = dict.fromkeys(("D", "F"), np.full(896, j, int))
    answers = {w: np.stack([s[w][1] for s in slots]) for w in ("D", "F")}
    for name, which in choices.items():
        d, f = (answers[w][which[w], np.arange(896)] for w in ("D", "F"))
        pct, paired = joint(d, f, truth)
        result[name]["DF"] = paired
        result[name]["pct"].update(pct)
        result[name]["choice"]["F"] = np.bincount(which["F"], minlength=len(slots)).tolist()
    return result


def coverage(before, record, t):
    writes, raw = record["writes"][:t], record["chosen"][:t]
    status = H.ledger(np.r_[before, writes], 3)["status"]
    train = status[len(before):]
    ii = np.arange(t)

    def count(ix):
        proposed, applied = raw[ix], writes[ix]
        ids = np.flatnonzero(ix & (raw != Q.REFUSE))
        streaks = np.split(ids, np.flatnonzero((np.diff(ids) != 1) | (np.diff(raw[ids]) != 0))+1)
        return dict(total=int(ix.sum()), refused=int((proposed == Q.REFUSE).sum()), accepted=len(ids),
                    keys=np.bincount(raw[ids], minlength=4).tolist(), rescued=int(record["rescued"][:t][ix].sum()),
                    longest=max(map(len, streaks)), writes=np.bincount(applied[applied < 3], minlength=3).tolist(),
                    **H.counts(train[ix]))

    old = H.ledger(before, 3)["status"] == H.LIVE
    return dict(mixed=count(ii < 31), pure=count(ii >= 31), within_board=count(ii % PERIOD >= 31),
                board_change=count((ii >= 31) & (ii % PERIOD < 31)), inherited_tail=H.counts(status[:len(before)][old]),
                **H.counts(train))


def movement(record, index):
    a, b = record["sums"][[0, index], 2].astype(np.float64)
    origin = a/np.linalg.norm(a)
    new = b/np.linalg.norm(b)
    return dict(cosine=float(origin@new), l2=float(np.linalg.norm(origin-new)),
                added=int(record["counts"][index, 2]-record["counts"][0, 2]))


def decide(rows):
    opening = rows["0"]["Key"]["pct"]
    early = rows["6000"]
    pct = early["Key"]["pct"]
    lost = opening["D_conflict"]-pct["D_conflict"]
    acquisition = max(pct["DF"], pct["F_conflict"]) >= 20
    gate = lost <= 20 and early["pure"]["committed"] > 0 and acquisition
    late = [int(t) for t in rows if int(t) >= 24000]
    failed = [t for t in late if not rows[str(t)]["passed"]]
    sustained = len(late) == 7 and not failed
    protection = (not any(early["pure"]["writes"]) and lost <= 20 and
                  not Y.floors(pct) and early["paddle"] >= 70)
    return dict(proceed=gate, loss=lost, acquisition=acquisition, protection_only=protection,
                failed=failed, advance=sustained)


def readings(folder, relative, record, before, saved, views, ticks, truth, copied):
    branches = []
    for j, prefix in enumerate(("", "permanent_")):
        rows = {}
        for i, t in enumerate(ticks):
            keys = {w: record[w+"_route"][i] for w in (*U.WORLDS, "F")}
            slots = views[j, t]
            row = rows[str(t)] = scores(slots, keys, truth, copied)
            require(row == json.loads((folder/f"{prefix}score_{t}.json").read_text()),
                    f"Wrong {prefix}scores at {t}")
            if not t and not j:
                original = C.scores(slots, keys, truth, copied)
                require(original == json.loads((relative/"Cede"/"score_48000.json").read_text()),
                        "Previous live scores changed")
            row["paddle"] = J.rate(row["Key"], "paddle")
            row["ball"] = J.rate(row["Key"], "ball")
            pct = row["Key"]["pct"]
            row["failed"] = Y.floors(pct)
            if pct["DF"] < 60:
                row["failed"].append("DF")
            if row["paddle"] < 70:
                row["failed"].append("paddle")
            row.update(A.changes(saved[j][t], saved[j][0]))
            row.update(coverage(before, record, t))
            row.update(passed=not row["failed"], d_key=movement(record, i))
        branches.append(rows)
    return branches


def audit(out, relative, vision, discs, letter, parent, cal, workers, replay):
    require(workers > 0, "Invalid CPU pool")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    folder = out/"Cede"
    with np.load(folder/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, U.LENGTH), "Unexpected horizon")
    ticks = tuple(t for t in L.SAVES if t <= end)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    reference = base["weights"].numpy()[ids], base["moments"].numpy()[:, ids], np.int64(base["updates"])
    old, before, hashes, opening = U.inherit(relative, ids)
    successor = rule()
    nearby, ftruth = questions(successor)
    movie = recording(out, relative, successor)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    clips, losses = I.observations(out, movie, np.full(96, PERIOD), model, workers)
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Changed reference calibration")
    flags = losses[:end].sum(1) > bounds["thresholds"]["Maximum"]
    record = R.route(A.features(clips[:end+28], end), flags, old, int(before[-1]), "Cede", ticks)
    require(not any(record[k].any() for k in ("requests", "held", "cede")), "Unexpected reallocation")
    require((record["mapping"] == [3, 0, 1, 2]).all(), "Changed ownership")
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    cases, histories, etruth = B.questions(parent, model)
    court, targets = J.open_cases()
    cases["Breakout"] = np.concatenate([S.lag(model.codes(torch.from_numpy(x)).detach().numpy())
                                       for x in np.split(court, 16)])
    for name, digest, w in (("letter_keys.npy", C.D.LETTER_KEYS, "E"),
                             ("breakout_keys.npy", C.COURT_KEYS, "Breakout")):
        require(A.digest(relative/name) == A.digest(out/name) == digest, "Changed extra keys")
        np.testing.assert_allclose(cases[w], np.load(out/name), rtol=1.e-10, atol=1.e-10, strict=True)
    R.lookup(record, cases)
    for w in U.WORLDS:
        np.testing.assert_array_equal(record[w+"_route"][0], old[w+"_route"][-1], strict=True)
    q = np.concatenate([S.lag(model.codes(torch.from_numpy(G.pixels(x))).detach().numpy())
                        for x in np.split(nearby, 14)])
    np.testing.assert_allclose(q, np.load(out/"nearby_keys.npy"), rtol=1.e-10, atol=1.e-10, strict=True)
    lookup(record, q)
    costs, device = trace(folder, relative, source, ticks, movie, record)
    writes = record["writes"]
    joined = C.joined_blocks(folder, before, hashes, writes)
    saved = U.snapshots(folder, ticks, ids, opening, before, writes, joined)
    print("Verified histories, every assignment, retained clocks and pending states", flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
        C.replay_prefix(codec, net, base, ids, reference, before, opening, movie, writes,
                        costs, saved, joined, None)
        print("Independent replay of first 1000 ticks verified", flush=True)
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth.update(E=etruth, F=ftruth)
    copied = Q.court_counts(J.detect(court[:, -1].copy(), targets, {}))
    views = forecasts(out, relative, saved, reference[0], model, base, ids, histories, nearby, court,
                      targets, workers)
    rows, slow = readings(folder, relative, record, before, saved, views, ticks, truth, copied)
    live, permanent = decide(rows), decide(slow)
    require(end == 6000 or live["proceed"], "Continued after a failed screen")
    result = dict(rows=rows, permanent=slow, live_decision=live, permanent_decision=permanent,
                  d_key=movement(record, -1), **coverage(before, record, end), **live)
    report = dict(arms={"Cede": result}, end=end, device=device, block=H.BLOCK,
                  proceed=live["proceed"], advance=live["advance"])
    archive(out/"summary.json", report, False)
    print("Pure F, D key and live decision", result["pure"], result["d_key"], live, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "relative", "vision", "discs", "letter", "parent", "cal"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    audit(**vars(parser.parse_args()))
