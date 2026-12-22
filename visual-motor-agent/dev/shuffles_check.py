"""Task 00365. Compare allocation on an extended random prelude and on a clean arrival."""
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
import repack_check as D
import shift_check as G
import synapse_check as Y
import transition_check as T
import twokeys_check as K
import unbroken_check as Z
import vectors_check as V
import veto_check as Q
import writer_check as W

ARMS = ("Immediate", "Agreement")
TICKS = (0, 500, 3000, 4096, 4596, 6000, 7096, 10096)
SEED, PREFIX, LENGTH, EXTRA = 365, 4096, 10096, 16
IDLE = 4


def pages(seed, count):
    return np.stack([np.random.default_rng([seed, j, 0]).permutation(16)
                     for j in range(count)]).astype(np.uint8)


def recording(out, nearby, relative):
    require(A.digest(relative/"frames.npy") == U.PREVIOUS, "Different previous frames")
    for name, digest in D.SHA.items():
        require(A.digest(nearby/name) == digest, "Different clean source "+name)
    new = pages(SEED, 586)
    # Include the 40 independent starting boards of the uneven stream and all E/F phases.
    recent = pages(364, 40)
    B.separate(np.concatenate([new, pages(362, 37), recent[::4], recent[1::4],
                               L.orbit(recent[2::4], L.substitution()).reshape(-1, 16),
                               L.orbit(recent[3::4], N.rule()).reshape(-1, 16)]))
    with np.load(out/"stream.npz") as f:
        fields = dict(boards=new, prefix=np.int64(PREFIX), length=np.int64(LENGTH), padding=np.int64(EXTRA))
        require(set(f) == set(fields), "Unexpected stream fields")
        for k, x in fields.items():
            np.testing.assert_array_equal(f[k], x, strict=True)
    movie = np.load(out/"frames.npy", mmap_mode="r")
    clean = np.load(nearby/"frames.npy", mmap_mode="r")
    require(movie.shape == (LENGTH+EXTRA+31, 64, 64) and movie.dtype == np.uint8, "Wrong movie")
    np.testing.assert_array_equal(movie[:31], np.load(relative/"frames.npy", mmap_mode="r")[-31:], strict=True)
    np.testing.assert_array_equal(movie[31:31+PREFIX], np.repeat(G.pixels(new), 7, axis=0)[:PREFIX], strict=True)
    np.testing.assert_array_equal(movie[31+PREFIX:], clean[31:31+6000+EXTRA], strict=True)
    return movie


def observations(out, model, movie, workers):
    clips = np.load(out/"clips.npy", mmap_mode="r")
    losses = np.load(out/"loss.npy", mmap_mode="r")
    n = LENGTH+EXTRA
    require(clips.shape == (n+28, 64, 4, 4) and losses.shape == (n, 2) and
            clips.dtype == losses.dtype == np.float32 and np.isfinite(clips).all()
            and np.isfinite(losses).all() and (losses >= 0).all(), "Invalid input scores")

    @torch.inference_mode()
    def encode(i):
        idx = np.arange(i, min(i+384, len(clips)))[:, None]+np.arange(4)
        expected = model.codes(torch.from_numpy(movie[idx]))[:, 0].numpy()
        np.testing.assert_array_equal(clips[i:i+len(idx)], expected, strict=True)

    @torch.inference_mode()
    def verify(i):
        Z.probe_batch(model, movie[i:i+95], clips[i:i+92], losses[i:i+64], np.empty((64, 4096)), 0)

    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        list(pool.map(encode, range(0, len(clips), 384)))
        list(pool.map(verify, range(0, n, 64)))
    return clips[:LENGTH+28], losses[:LENGTH]


def details(record, tests, prefix):
    events = np.flatnonzero(record["split"])
    require(len(events) <= 1, "Multiple allocations")
    tick = int(events[0])+1 if len(events) else None
    # A block ending at t covers endpoint ticks t-31 .. t. Union of complete
    # samples covers observed frames t-62 .. t, including any inherited tail.
    for test in tests:
        test["mixed"] = any(test["first"]-31 <= boundary < test["last"] for boundary in (0, prefix))
        test["crossing"] = test["first"] <= prefix < test["last"]
    if tick:
        require(tests[-1]["last"] == tick and not tests[-1]["rejected"] and
                tests[-1]["parent"] == record["parent"], "Wrong allocation trigger")
    return dict(split=tick, parent=int(record["parent"]), false_allocation=bool(tick and tick <= prefix),
                f_tick=(tick-prefix if tick and tick > prefix else None), tests=tests,
                rejected=sum(t["rejected"] for t in tests), mixed_trigger=tests[-1]["mixed"] if tick else None,
                crossing=tests[-1]["crossing"] if tick else None, requests=int(record["requests"].sum()),
                held=int(record["held"].sum()))


def decisions(out, nearby, parent, cal, discs, old, clips, losses):
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Different calibration")
    cutoff = bounds["thresholds"]["Maximum"]
    raw = E.archived(parent/"keys.npz", E.KEYS)
    queries = {w: raw[w] for w in ("A", "D", "Discs")}
    for w, stem in (("F", "nearby"), ("E", "letter"), ("Breakout", "breakout")):
        name = stem+"_keys.npy"
        require(A.digest(out/name) == D.SHA[name], "Different open visual signature")
        queries[w] = np.load(out/name)
    clean_clips = np.load(nearby/"clips.npy", mmap_mode="r")[:6028]
    clean_high = np.load(nearby/"loss.npy")[:6000].sum(1) > cutoff
    clean, clean_tests = C.route(A.features(clean_clips, 6000), clean_high, old, (0, 500, 3000, 6000))
    D.lookup(clean, queries)
    K.selection(out/"clean.npz", clean)
    flags = losses.sum(1) > cutoff
    baseline = D.route(A.features(clips, LENGTH), flags, old, TICKS)
    agreement, tests = C.route(A.features(clips, LENGTH), flags, old, TICKS)
    require(tests and tests[0]["last"] == int(np.flatnonzero(baseline["split"])[0])+1, "Wrong first block")
    before = tests[0]["last"]-1
    for k in ("chosen", "writes", "requests", "held", "rescued"):
        np.testing.assert_array_equal(baseline[k][:before], agreement[k][:before], strict=True)
    records = dict(Immediate=baseline, Agreement=agreement)
    for name, record in records.items():
        D.lookup(record, queries)
        K.selection(out/name/"selection.npz", record)
    first = dict(tests[0], rejected=False, tested=False)
    report = dict(Immediate=details(baseline, [first], PREFIX), Agreement=details(agreement, tests, PREFIX))
    return records, report, details(clean, clean_tests, 0)


def trace(folder, relative, source, movie, writes):
    expected = dict(arm=folder.name, source=source, source_arm="Cede", seed=SEED, block=H.BLOCK,
                    saves=list(TICKS), resume_sha256=A.digest(relative/"Cede"/"48000.npz"),
                    private=15808, shared=2683392, lr=A.LR)
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"device", "torch", "cuda"}
            and all(info[k] == v for k, v in expected.items()), "Incorrect training metadata")
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Unexpected training archive")
        np.testing.assert_array_equal(f["chosen"], writes, strict=True)
        raw = np.frombuffer(hashlib.sha256(movie[:31+LENGTH]).digest(), np.uint8)
        np.testing.assert_array_equal(f["sha256"], raw, strict=True)
        loss = f["losses"]
    active = writes < IDLE
    require(loss.shape == (LENGTH, 2) and loss.dtype == np.float32 and np.isfinite(loss).all()
            and (loss[active] >= 0).all() and (loss[~active] == -1).all(), "Invalid losses")
    return loss, info["device"]


def residents(event, parent, tick):
    return np.asarray([parent, 3] if event and tick >= event else [0, 1, 2], np.int64)


def clocks(prior, writes, opening, event, owner):
    joined = np.r_[prior, writes]
    origin = H.ledger(prior, IDLE)
    old = opening[1][2]-np.bincount(prior[origin["status"] == H.STORED], minlength=3)
    n = len(prior)
    source = None
    if event:
        at = H.ledger(joined[:n+event-1], IDLE)
        require(at["active"] == IDLE and 0 <= owner < 3, "Invalid parent at split")
        copied = old[owner]+((at["status"] == H.STORED) & (joined[:n+event-1] == owner)).sum()
        source = at["confirmed"][owner]
    for tick in TICKS:
        applied = joined[:n+tick]
        plan = H.ledger(applied, IDLE)
        start = np.r_[old, copied] if event and tick >= event else old
        stored = start+np.bincount(applied[plan["status"] == H.STORED], minlength=len(start))
        live = stored+np.bincount(applied[plan["status"] == H.LIVE], minlength=len(start))
        yield tick, plan, stored, live, source


def snapshots(folder, ids, opening, prior, writes, hashes, event, parent):
    visible, slow, pending = {}, {}, {}
    origin = H.ledger(prior, IDLE)
    for t, plan, stored, live, source in clocks(prior, writes, opening, event, parent):
        owners = residents(event, parent, t)
        slow[t] = D.state(folder/f"slow_{t}.npz", ids, owners, stored)
        visible[t] = D.state(folder/f"{t}.npz", ids, owners, live)
        pending[t] = H.pending_state(folder/f"pending_{t}.npz", len(ids), plan, stored, hashes)
        for j in range(len(stored)):
            when = plan["confirmed"][j]
            original = j
            if j == 3 and when is None:
                when, original = source, parent
            if j in owners:
                state = D.row(slow[t], j, owners)
                if when is None:
                    T.equal_state(state, H.row(opening[1], original))
                else:
                    np.testing.assert_array_equal(H.digest(*state), hashes[when], strict=True)
            else:
                require(when in (origin["pending"], origin["confirmed"][j]), "Retired writer changed")
                expected = opening[2][0] if when == origin["pending"] else opening[1][0][j]
                np.testing.assert_array_equal(slow[t][0][j], expected, strict=True)
            if j != plan["active"]:
                np.testing.assert_array_equal(slow[t][0][j], visible[t][0][j], strict=True)
                if j in owners:
                    T.equal_state(D.row(visible[t], j, owners), D.row(slow[t], j, owners))
        if plan["pending"] == len(prior)+t:
            T.equal_state(D.row(visible[t], plan["active"], owners), pending[t])
    for branch, initial in zip((visible, slow, pending), opening, strict=True):
        T.equal_state(branch[0], initial)
    return visible, slow, pending


def replay_prefix(codec, net, base, ids, prior, opening, movie, writes, costs, saved, hashes, event, parent):
    """Include at least the first 128 child ticks even when recruitment happens late."""
    end = min(len(writes), max(1000, (event or 0)+127))
    n = len(prior)
    before = H.ledger(prior, IDLE)
    trajectory = {before["pending"]: opening[2]}
    joined = np.r_[prior, writes[:end]]
    split = H.ledger(joined[:n+event-1], IDLE) if event else None

    def point(j, when):
        if j == 3 and when is None:
            j, when = parent, split["confirmed"][parent]
        if when in trajectory:
            return trajectory[when]
        require(when == before["confirmed"][j], "Unexplained confirmation")
        return H.row(opening[1], j)

    for a, b, j in H.spans(writes[:end], IDLE):
        initial = H.ledger(joined[:n+a], IDLE)
        start = H.row(opening[0], j) if not a and j == before["active"] else point(j, initial["confirmed"][j])
        marks = {k-n for k in hashes if n+a < k <= n+b} | {b}
        marks.update(t for t in TICKS if a < t <= b)
        for hi in sorted(marks):
            v, m, loss = P.replay(codec, net, base, ids, start, movie[a:hi+31].copy(), A.LR)
            np.testing.assert_array_equal(loss, costs[a:hi], strict=True)
            start = trajectory[n+hi] = v, m, np.int64(start[2]+hi-a)
            if n+hi in hashes:
                np.testing.assert_array_equal(H.digest(*start), hashes[n+hi], strict=True)
            a = hi
    for t in TICKS:
        if not 0 < t <= end:
            continue
        plan = H.ledger(joined[:n+t], IDLE)
        owner = residents(event, parent, t)
        for j in range(len(saved[0][t][0])):
            state = point(j, plan["confirmed"][j])
            if j in owner:
                T.equal_state(state, D.row(saved[1][t], j, owner))
                live = trajectory[n+t] if plan["active"] == j else state
                T.equal_state(live, D.row(saved[0][t], j, owner))
            else:
                np.testing.assert_array_equal(saved[1][t][0][j], state[0], strict=True)
        if plan["pending"] is not None:
            T.equal_state(saved[2][t], trajectory[plan["pending"]])
    return end


def coverage(prior, record, t, prefix=PREFIX):
    w = record["writes"][:t]
    raw = record["chosen"][:t]
    ledger = H.ledger(np.r_[prior, w], IDLE)
    status = ledger["status"][len(prior):]
    ii = np.arange(t)
    pure = ii >= prefix+31
    after = record["split"][:t].cumsum() > 0
    accepted = raw != Q.REFUSE
    active = w < IDLE
    retained = status == H.STORED
    allowed = np.where(after, (raw == 4) | (raw == int(record["parent"])+1), raw < 4)
    wrong = ~pure | (w != 3)

    def count(ix):
        def tally(values, sel, n):
            return np.bincount(values[ix & sel], minlength=n).tolist()
        return dict(total=int(ix.sum()), accepted=int((ix & accepted).sum()), refused=int((ix & ~accepted).sum()),
                    keys=tally(raw, accepted, 5), incorporated=tally(raw, accepted & allowed & (raw > 0), 5),
                    writes=tally(w, active, 4), confirmed=tally(w, retained, 4),
                    wrong_write=int((ix & active & wrong).sum()), wrong_committed=int((ix & retained & wrong).sum()),
                    **H.counts(status[ix]))

    incoming = ii < 31
    change = (ii >= prefix) & (ii < prefix+31)
    old = H.ledger(prior, IDLE)["status"] == H.LIVE
    return dict(incoming=count(incoming), transition=count(change), mixed=count(incoming | change),
                decoy=count((ii >= 31) & (ii < prefix)), pure=count(pure),
                inherited_tail=H.counts(ledger["status"][:len(prior)][old]), **H.counts(status))


def short_match(folder, original, record, costs):
    """Assess how much of the F segment is shared, independently of the prelude length."""
    out = {}
    with np.load(original/"selection.npz") as before:
        for k in ("chosen", "writes"):
            out[k+"_changed"] = int(np.count_nonzero(record[k][PREFIX:] != before[k][B.PREFIX:]))
    with np.load(original/"training.npz") as before:
        out["loss_changed"] = int(np.count_nonzero(np.any(costs[PREFIX:] != before["losses"][B.PREFIX:], 1)))
    for prefix in ("", "slow_", "pending_"):
        for n in (0, 500, 6000):
            with np.load(folder/f"{prefix}{PREFIX+n}.npz") as a, np.load(original/f"{prefix}{B.PREFIX+n}.npz") as b:
                out[f"{prefix}identical_{n}"] = set(a) == set(b) and all(
                    a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]) for k in a)
    return out


def readings(folder, original, repack, record, prior, saved, views, truth, copied, entry):
    branches = []
    event, owner = entry["split"], entry["parent"]
    for j, prefix in enumerate(("", "permanent_")):
        rows = {}
        for i, t in enumerate(TICKS):
            slots = views[j, t]
            keys = {w: record[w+"_route"][i] for w in B.WORLDS}
            row = rows[str(t)] = N.scores(slots, keys, truth, copied)
            require(row == json.loads((folder/f"{prefix}score_{t}.json").read_text()), "Changed scores")
            if not t:
                require(row == json.loads((repack/"Cede"/f"{prefix}score_0.json").read_text()),
                        "Changed opening predictions")
            reference = saved[j][0][0]
            if event and t >= event:
                row["ForcedF"] = B.paired(slots, keys, truth, copied)
                require(row["ForcedF"]["pct"]["F"] == row["Fourth"]["pct"]["F"] and
                        row["ForcedF"]["pct"]["D"] == row["Key"]["pct"]["D"], "Wrong forced child")
                row["forced_gain"] = row["ForcedF"]["pct"]["DF"]-row["Key"]["pct"]["DF"]
                reference = np.vstack([reference, saved[1][0][0][owner]])
            exposure = max(t-PREFIX, 0)
            for name, root, at in (("repack", repack/"Cede", exposure),
                                   ("short", original, B.PREFIX+exposure)):
                if exposure not in (500, 6000) and not (name == "repack" and exposure == 3000):
                    continue
                previous = json.loads((root/f"{prefix}score_{at}.json").read_text())["Key"]
                row["vs_"+name] = {k: v-previous["pct"][k] for k, v in row["Key"]["pct"].items()}
            row.update(A.changes(saved[j][t], (reference,)))
            row.update(coverage(prior, record, t))
            count = sum((np.array(row[k]["incorporated"]) for k in
                        ("incoming", "decoy", "transition", "pure")), np.zeros(5, int))
            np.testing.assert_array_equal(count, record["counts"][i]-record["counts"][0])
            failed = B.grade(row)
            row.update(f_ticks=exposure, resident=residents(event, owner, t).tolist(), failed=failed,
                       passed=not failed, d_key=N.movement(record, i),
                       paddle=J.rate(row["Key"], "paddle"), ball=J.rate(row["Key"], "ball"))
        branches.append(rows)
    live, slow = branches
    end = str(LENGTH)
    counts = coverage(prior, record, LENGTH)
    stable = not (counts["mixed"]["committed"] or counts["decoy"]["committed"]
                  or counts["pure"]["wrong_committed"])
    acquired = counts["pure"]["confirmed"][3] > 0 and live[end]["passed"] and slow[end]["passed"]
    return dict(**entry, **counts, rows=live, permanent=slow, safe=stable, acquired=acquired,
                live_passed=live[end]["passed"], permanent_passed=slow[end]["passed"],
                advance=bool(acquired and stable and not entry["false_allocation"]))


def audit(out, relative, nearby, repack, decoy, cohere, vision, discs, letter, parent, cal, arms, workers, replay):
    require(tuple(arms) == ARMS and workers > 0, "Expected both matched policies")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    old, prior, hashes, opening = U.inherit(relative, ids)
    prior[prior == 3] = IDLE
    movie = recording(out, nearby, relative)
    clips, losses = observations(out, model, movie, workers)
    records, reports, clean = decisions(out, nearby, parent, cal, discs, old, clips, losses)
    print("Reconstructed recordings and all refusal blocks. Clean routing tick", clean["split"], flush=True)
    saved, costs, devices, comparisons = {}, {}, {}, {}
    original = dict(Immediate=decoy/"Cede", Agreement=cohere/"Cede")
    if replay:
        codec, net = V.initial(vision, "cuda")
    for name in ARMS:
        folder, record = out/name, records[name]
        event, owner = reports[name]["split"], reports[name]["parent"]
        writes = record["writes"]
        costs[name], devices[name] = trace(folder, relative, source, movie, writes)
        joined = D.blocks(folder, prior, writes, hashes)
        saved[name] = snapshots(folder, ids, opening, prior, writes, joined, event, owner)
        comparisons[name] = short_match(folder, original[name], record, costs[name])
        print(name, "Verified clocks and optimizer ownership, split, parent", event, owner, flush=True)
        if replay:
            end = replay_prefix(codec, net, base, ids, prior, opening, movie, writes, costs[name],
                                saved[name], joined, event, owner)
            print(name, "Independent AdamW replay through", end, flush=True)
    require(len(set(devices.values())) == 1, "Mismatched hardware")
    first = reports["Immediate"]["split"]-1
    np.testing.assert_array_equal(costs["Immediate"][:first], costs["Agreement"][:first], strict=True)
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    etape, etruth = L.questions(L.substitution())
    ftape, ftruth = N.questions(N.rule())
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth.update(E=etruth, F=ftruth)
    court, targets = J.open_cases()
    copied = Q.court_counts(J.detect(court[:, -1].copy(), targets, {}))
    stride = LENGTH+1
    combined = [{a*stride+t: saved[name][j][t] for a, name in enumerate(ARMS) for t in TICKS}
                for j in (0, 1)]
    views = N.forecasts(out, repack, combined, base["weights"].numpy()[ids], model, base, ids,
                        etape, ftape, court, targets, workers)
    results = {}
    for i, name in enumerate(ARMS):
        decoded = {(j, t): views[j, i*stride+t] for j in (0, 1) for t in TICKS}
        r = results[name] = readings(out/name, original[name], repack, records[name], prior, saved[name],
                                     decoded, truth, copied, reports[name])
        r["short_match"] = comparisons[name]
        print(name, "Early allocation, safe, acquired", r["false_allocation"], r["safe"], r["acquired"],
              flush=True)
    report = dict(arms=results, clean=clean, end=LENGTH, device=devices["Immediate"], block=H.BLOCK,
                  storage=dict(before=D.budget(3), after=D.budget(4), temporary_sum=16384),
                  advance=results["Agreement"]["advance"])
    archive(out/"summary.json", report, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "relative", "nearby", "repack", "decoy", "cohere", "vision", "discs", "letter", "parent", "cal"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    audit(**vars(parser.parse_args()))
