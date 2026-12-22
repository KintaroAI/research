"""Task 00359. Independently reconstruct the guarded arrival and compare it with immediate keys."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import buffer_check as H
import cede_check as C
import circuit_check as U
import competition_check as L
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import fourth_check as J
import nearby_check as N
import relative_check as R
import repack_check as D
import synapse_check as Y
import transition_check as T
import vectors_check as V
import veto_check as Q
import writer_check as W

TICKS = (0, 500, 3000, 6000)
WORLDS = (*U.WORLDS, "F")
GUARD = "7aeaa5a476f55c39d8b0d237bf2e5642c8957b52a3f714804d874893c1b3109e"
BLOCKS = "745649849cd82d2aa322c1e9b98aaae17a27bd6e8f35554dbc319fbc29e7a2b8"


def route(features, flags, old, ticks=TICKS):
    """Use the incoming proposals only for the write gate. Start a distinct key ledger at tick one."""
    centers, counts, high, mapping = (old[k][-1].copy() for k in D.FIELDS)
    np.testing.assert_array_equal(mapping, [3, 0, 1, 2])
    prefix = old["chosen"][-31:]
    previous = int(prefix[-1])
    run = int(np.cumprod(prefix[::-1] == previous).sum())
    n = len(flags)
    require(len(prefix) == 31 and ticks[0] == 0 and ticks[-1] == n, "Unexpected timeline")
    keys = np.empty(n, np.uint8)
    writes = np.full(n, 3, np.uint8)
    similarity, threshold = np.empty((2, n), np.float64)
    rescued, promoted, added = np.zeros((3, n), bool)
    chunks = np.zeros((2, centers.shape[1]), np.float32)
    highs = np.zeros(2, np.int64)
    age = 0
    states = []

    def capture():
        work = age//32 % 2
        states.append((centers.copy(), counts.copy(), high.copy(), mapping.copy(),
                       chunks[work].copy(), chunks[1-work].copy(), age, highs[work], highs[1-work]))

    capture()
    for i, (x, flag) in enumerate(zip(features, flags, strict=True)):
        j, similarity[i], threshold[i], rescued[i] = R.admit(x, flag, centers, counts, high, previous)
        keys[i] = j
        run = (run+1 if previous == j else 1) if j != Q.REFUSE else 0
        if run >= 32:
            writes[i] = mapping[j]
        if writes[i] == 3 or j != previous:
            chunks.fill(0)
            highs.fill(0)
            age = 0
        if writes[i] < 3:
            active = age//32 % 2
            chunks[active] += x
            highs[active] += flag
            age += 1
            if age >= 64 and age % 32 == 0:
                centers[j] += chunks[1-active]
                counts[j] += 32
                high[j] += highs[1-active]
                chunks[1-active].fill(0)
                highs[1-active] = 0
                promoted[i] = True
                added[i-63:i-31] = True
        previous = j
        if i+1 in ticks:
            capture()
    np.testing.assert_array_equal(added, H.ledger(writes, 3)["status"] == H.STORED)
    fields = (*D.FIELDS, "work", "pending", "age", "flags", "pending_flags")
    return dict(zip(fields, map(np.stack, zip(*states, strict=True)), strict=True),
                ticks=np.array(ticks, np.int64), chosen=keys, writes=writes, rescued=rescued,
                similarity=similarity, threshold=threshold, promoted=promoted, incorporated=added)


def inputs(out, nearby, guard, parent, cal, discs, old):
    for name, expected in D.SHA.items():
        require(A.digest(nearby/name) == expected, "Wrong certified observations "+name)
    n = TICKS[-1]
    movie = np.load(out/"frames.npy", mmap_mode="r")
    np.testing.assert_array_equal(movie, np.load(nearby/"frames.npy", mmap_mode="r")[:n+31], strict=True)
    clips = np.load(nearby/"clips.npy", mmap_mode="r")
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Changed thresholds")
    flags = np.load(nearby/"loss.npy")[:n].sum(1) > bounds["thresholds"]["Maximum"]
    record = route(A.features(clips[:n+28], n), flags, old)
    original = E.archived(parent/"keys.npz", E.KEYS)
    cases = {k: original[k] for k in ("A", "D", "Discs")}
    for w, stem in (("E", "letter"), ("F", "nearby"), ("Breakout", "breakout")):
        cases[w] = np.load(nearby/f"{stem}_keys.npy")
    D.lookup(record, cases)
    expected = E.archived(guard/"Arrival"/"selection.npz", GUARD)
    require(set(record) == set(expected), "Different guarded fields")
    with np.load(out/"Cede"/"selection.npz") as data:
        for k, v in expected.items():
            np.testing.assert_array_equal(data[k], v, strict=True, err_msg="Guarded replay "+k)
    for k in ("requests", "held", "cede"):
        record[k] = np.zeros(n, bool)
    return movie, record


def identical(current, previous):
    with np.load(current) as a, np.load(previous) as b:
        require(set(a) == set(b), "Different archive fields "+current.name)
        for k in b:
            np.testing.assert_array_equal(a[k], b[k], strict=True, err_msg=current.name+" "+k)


def compare(out, nearby, saved, record, costs):
    folder, control = out/"Cede", nearby/"Cede"
    old = E.archived(control/"selection.npz", D.CONTROL)
    trace = E.archived(control/"training.npz", D.COSTS)
    E.archived(control/"blocks.npz", BLOCKS)
    np.testing.assert_array_equal(record["writes"], old["writes"], strict=True)
    np.testing.assert_array_equal(costs, trace["losses"], strict=True)
    for name in ("blocks.npz", "training.npz"):
        identical(folder/name, control/name)
    for t in TICKS:
        for prefix in ("", "pending_", "slow_"):
            name = f"{prefix}{t}.npz"
            identical(folder/name, control/name)
        for branch in saved[:2]:
            T.equal_state(H.row(branch[t], 1), H.row(branch[0], 1))
    names = {p.name for p in (nearby/"forecasts").glob("*.npz")}
    require(names == {p.name for p in (out/"forecasts").glob("*.npz")}, "Different predictor inventory")
    for name in names:
        identical(out/"forecasts"/name, nearby/"forecasts"/name)
    return old


def contrast(row, control, keys, old, slots, truth):
    """Count changed answers separately from changed read choices on the same histories."""
    changes = {w: int(np.count_nonzero(keys[w] != old[w])) for w in WORLDS}
    require(all(changes[w] == 0 for w in U.WORLDS), "Changed existing-world route")
    require(all(row[k] == v for k, v in control.items() if k != "Key"), "Changed auxiliary scores")
    pairs = {}
    for w in ("D", "F"):
        answers = np.stack([s[w][1] for s in slots])
        pairs[w] = [answers[q[w], np.arange(896)] == truth[w] for q in (keys, old)]
    changed = truth["D"] != truth["F"]
    live, prior = pairs["F"]
    current = live & pairs["D"][0] & changed
    baseline = prior & pairs["D"][1] & changed
    require(int(current.sum()) == row["Key"]["DF"] and int(baseline.sum()) == control["Key"]["DF"],
            "Mismatched conflict counts")
    return dict(queries=changes, gained=int((live & ~prior).sum()), lost=int((prior & ~live).sum()),
                paired_gained=int((current & ~baseline).sum()), paired_lost=int((baseline & ~current).sum()),
                delta={k: v-control["Key"]["pct"][k] for k, v in row["Key"]["pct"].items()})


def results(nearby, record, old, before, branches, views, truth, copied):
    for j, (prefix, rows) in enumerate(zip(("", "permanent_"), branches, strict=True)):
        for i, t in enumerate(TICKS):
            row = rows[str(t)]
            now, original = ({w: r[w+"_route"][i] for w in WORLDS} for r in (record, old))
            slots = views[j, t]
            control = N.scores(slots, original, truth, copied)
            path = nearby/"Cede"/f"{prefix}score_{t}.json"
            require(control == json.loads(path.read_text()), "Old reader recount failed")
            current = {k: row[k] for k in control}
            row["vs_nearby"] = contrast(current, control, now, original, slots, truth)
            row["vs_nearby"]["d_key"] = N.movement(old, i)
            row["vs_nearby"]["proposals"] = int((record["chosen"][:t] != old["chosen"][:t]).sum())
            require(row["Key"]["pct"]["D"] == rows["0"]["Key"]["pct"]["D"]
                    and row["Key"]["pct"]["D_conflict"] == rows["0"]["Key"]["pct"]["D_conflict"],
                    "D score changed")
    fixed = all(np.array_equal(v, record[k][0]) for k in D.FIELDS for v in record[k])
    require(fixed and not record["promoted"].any() and not record["incorporated"].any(),
            "Unexpected guarded key change")
    rows, slow = branches
    live, permanent = N.decide(rows), N.decide(slow)
    updates = N.coverage(before, record, TICKS[-1])
    require(not any(updates["pure"]["writes"]) and not updates["pure"]["committed"],
            "Unexpected F write")
    return dict(rows=rows, permanent=slow, live_decision=live, permanent_decision=permanent,
                d_key=N.movement(record, -1), keys_fixed=fixed, d_state_fixed=True,
                extra_sums_bytes=record["work"][0].nbytes+record["pending"][0].nbytes,
                same_training=True, same_forecasts=True, **updates, **live)


def audit(out, relative, nearby, guard, vision, discs, letter, parent, cal, workers, replay):
    require(workers > 0, "Invalid worker count")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    folder = out/"Cede"
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    reference = base["weights"].numpy()[ids], base["moments"].numpy()[:, ids], np.int64(base["updates"])
    previous, before, hashes, opening = U.inherit(relative, ids)
    movie, record = inputs(out, nearby, guard, parent, cal, discs, previous)
    costs, device = N.trace(folder, relative, source, TICKS, movie, record)
    writes = record["writes"]
    joined = C.joined_blocks(folder, before, hashes, writes)
    saved = U.snapshots(folder, TICKS, ids, opening, before, writes, joined)
    old = compare(out, nearby, saved, record, costs)
    print("Guarded choices, immediate-control training, checkpoints and forecasts verified", flush=True)
    if replay:
        require((writes[1000:] == 3).all(), "Expected every update within replay range")
        codec, net = V.initial(vision, "cuda")
        C.replay_prefix(codec, net, base, ids, reference, before, opening, movie, writes,
                        costs, saved, joined, None)
        print("Independent AdamW replay of every applied update verified", flush=True)
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    etape, etruth = L.questions(L.substitution())
    ftape, ftruth = N.questions(N.rule())
    court, targets = J.open_cases()
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth.update(E=etruth, F=ftruth)
    copied = Q.court_counts(J.detect(court[:, -1].copy(), targets, {}))
    views = N.forecasts(out, relative, saved, reference[0], model, base, ids, etape, ftape, court,
                        targets, workers)
    branches = N.readings(folder, relative, record, before, saved, views, TICKS, truth, copied)
    result = results(nearby, record, old, before, branches, views, truth, copied)
    report = dict(arms={"Cede": result}, end=TICKS[-1], device=device, block=H.BLOCK,
                  proceed=result["proceed"], advance=result["advance"])
    archive(out/"summary.json", report, False)
    print("Key movement and permanent F updates", result["d_key"], result["pure"]["committed"],
          "Extra bytes", result["extra_sums_bytes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "relative", "nearby", "guard", "vision", "discs", "letter", "parent", "cal"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    audit(**vars(parser.parse_args()))
