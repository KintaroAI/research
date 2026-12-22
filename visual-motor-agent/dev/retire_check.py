"""Task 00341. Audit substitution losses, slot recycling and both causal continuations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import bound_check as B
import competition_check as C
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import packed_check as P
import synapse_check as Y
import vectors_check as V
import veto_check as Q
import writer_check as W

ARMS = ("Lower", "Higher")
TRACE = "534765eaa9288cbb3702ee89b98b1fb6ecd71b92ca51f748b3b746bda951d437"
OPEN = "32a385fed7b6be7e82adba4d828224f1982c00410a005d45f281c29b8abb5344"
BEGIN, END = 216000, 240000


def peers(counts, high):
    familiar = np.flatnonzero((counts > 0) & (high*2 <= counts))
    require(len(familiar) == 2, "Expected exactly one pair of familiar writers")
    first, second = familiar
    other = np.full(4, 3, np.uint8)
    other[first], other[second] = second, first
    return other


def totals(proposed, written, data):
    writer, peer = data["writer"], data["peer"]
    skipped = writer == 3
    active = peer != 3
    require(not np.any(skipped & active) and np.all(peer[active] != writer[active]),
            "Invalid calibration pair")
    blocked = np.bincount(proposed[skipped], minlength=3)
    samples = np.bincount(writer[active], minlength=3)
    sums = {}
    for name in ("self_loss", "peer_loss"):
        a = data[name]
        require(a.shape == (len(peer), 2) and a.dtype == np.float32 and np.isfinite(a).all()
                and (a[active] >= 0).all() and (a[~active] == -1).all(), "Invalid probe costs")
        sums[name] = [float(a[active & (writer == k)].sum(dtype=np.float64)) for k in range(3)]
    ratio = [None]*3
    candidates = np.flatnonzero(samples).tolist()
    require(len(candidates) == 2, "Missing comparator")
    for k in candidates:
        require(sums["self_loss"][k] > 0, "Zero self cost")
        ratio[k] = sums["peer_loss"][k]/sums["self_loss"][k]
    low, high = sorted(candidates, key=ratio.__getitem__)
    return dict(retire=low, survivor=high, ratio=ratio, probes=len(writer),
                samples=samples.tolist(), blocked=int(skipped.sum()), blocked_by_slot=blocked.tolist(),
                no_peer=int((~active & ~skipped).sum()), writes=np.bincount(written, minlength=4)[:3].tolist(),
                **sums)


def writer_runs(written):
    active = np.flatnonzero(written < 3)
    starts = active[np.r_[True, np.diff(written[active]) != 0]]
    return starts, written[starts]


@torch.inference_mode()
def probe(model, weights, ids, private, frames, starts):
    """Evaluate a fixed set of private values on completed 32-frame windows."""
    w = weights.index_copy(0, torch.from_numpy(ids), torch.from_numpy(private))
    torch.nn.utils.vector_to_parameters(w, model.predictor.parameters())
    x = torch.from_numpy(frames[starts[:, None]+np.arange(32)])
    z = model.codes(x[:, :24])
    y = z[:, -1:]+model.predictor.ahead_block(z)
    code = (y-model.codes(x[:, 24:])).double().square().flatten(1).mean(1)
    pixel = (model.paint(y).double()-x[:, 24:].double()/255).square().flatten(1).mean(1)
    return np.column_stack((code.numpy(), pixel.numpy()))


def calibration(out, start, old, initial, model, base, ids):
    folder = start/"Steady"
    prior = E.archived(folder/"216000.npz", OPEN)
    np.testing.assert_array_equal(prior["indices"], ids, strict=True)
    actual = E.archived(folder/"training.npz", TRACE)
    selected = old["chosen"][BEGIN:END]
    written = Q.writes(old["chosen"][:BEGIN], selected, 3)
    np.testing.assert_array_equal(written, actual["chosen"][BEGIN:END], strict=True)
    costs = actual["losses"][BEGIN:END]
    ticks = np.arange(BEGIN+1, END+1, 61, dtype=np.int64)
    at = ticks-BEGIN-1
    pair = peers(old["counts"][-2], old["high"][-2])
    with np.load(out/"calibration.npz") as f:
        require(set(f) == {"tick", "writer", "peer", "self_loss", "peer_loss"}, "Wrong probes")
        data = dict(f)
    for k, a in (("tick", ticks), ("writer", written[at]), ("peer", pair[written[at]])):
        np.testing.assert_array_equal(data[k], a, strict=True, err_msg=k)
    usable = data["peer"] < 3
    np.testing.assert_array_equal(data["self_loss"][usable], costs[at[usable]], strict=True)
    result = totals(selected[at], written, data)
    claimed = json.loads((out/"calibration.json").read_text())
    require(set(result) == set(claimed), "Wrong calibration report")
    for k, v in result.items():
        if k in ("ratio", "self_loss", "peer_loss"):
            require(len(claimed[k]) == len(v), "Wrong calibration vector")
            for x, y in zip(v, claimed[k], strict=True):
                if x is None:
                    require(y is None, "Unexpected peer ratio")
                else:
                    np.testing.assert_allclose(y, x, rtol=1e-12, atol=1e-12)
        else:
            require(v == claimed[k], f"Wrong calibration field {k}")
    # Nonwriting peers are constant from one writer change until the next.
    starts, owner = writer_runs(written)
    with np.load(out/"calibration_states.npz") as f:
        require(set(f) == {"ticks", "values"}, "Wrong writer-change fields")
        np.testing.assert_array_equal(f["ticks"], starts+BEGIN+1, strict=True)
        states = f["values"]
    require(states.shape == (len(starts), 3, len(ids)) and states.dtype == np.float32
            and np.isfinite(states).all(), "Invalid writer-change values")
    np.testing.assert_array_equal(states[0], prior["values"], strict=True)
    for i, j in enumerate(owner):
        later = states[i+1] if i+1 < len(states) else initial[0]
        idle = np.arange(3) != j
        np.testing.assert_array_equal(states[i, idle], later[idle], strict=True)
    frames = np.load(start/"frames.npy", mmap_mode="r")
    require(hashlib.sha256(frames).hexdigest() == C.PREVIOUS, "Changed earlier recording")
    movie = frames[BEGIN:END+31]
    checked = 0
    for i, (a, b) in enumerate(zip(starts, np.r_[starts[1:], len(written)], strict=True)):
        idx = usable & (at >= a) & (at < b)
        observed = probe(model, base["weights"], ids, states[i, owner[i]], movie, np.array([a]))
        np.testing.assert_allclose(observed, costs[a:a+1], atol=.0001, rtol=.0001)
        if not idx.any():
            continue
        substitute = pair[owner[i]]
        require(np.all(data["peer"][idx] == substitute), "Peer changed within a writer run")
        prediction = probe(model, base["weights"], ids, states[i, substitute], movie, at[idx])
        np.testing.assert_allclose(prediction, data["peer_loss"][idx], atol=.0001, rtol=.0001)
        checked += int(idx.sum())
    require(checked == int(usable.sum()), "Incomplete peer verification")
    return result


def route(keys, flags, old, ticks, retire, survivor):
    """Keep the old reader and all its parameters until 32 requests have accumulated."""
    sums, counts, high = (old[k][-1].copy() for k in ("sums", "counts", "high"))
    require(sums.shape[0] == 3 and peers(counts, high)[retire] == survivor
            and 0 <= survivor < 3 and ticks[0] == 0 and ticks[-1] == len(flags),
            "Invalid recycling schedule")
    previous = int(old["chosen"][-1])
    snapshots = [(sums.copy(), counts.copy(), high.copy())]
    chosen = np.full(len(flags), Q.REFUSE, np.uint8)
    similarity, threshold = np.empty((2, len(flags)), np.float64)
    requests, held = np.zeros((2, len(flags)), bool)
    commit = None
    for i, (x, unusual) in enumerate(zip(keys, flags, strict=True)):
        slot, similarity[i], threshold[i] = B.admit(x, unusual, sums, counts, high, previous, True, .05)
        if commit is None and slot == Q.REFUSE:
            requests[i] = True
            if i >= 31 and requests[i-31:i+1].all():
                commit = i+1
                slot = retire
                for a in (sums, counts, high):
                    a[survivor] += a[retire]
                    a[retire] = 0
            else:
                held[i] = True
        previous = chosen[i] = slot
        if slot != Q.REFUSE:
            sums[slot] += x
            counts[slot] += 1
            high[slot] += unusual
        if i+1 in ticks:
            snapshots.append((sums.copy(), counts.copy(), high.copy()))
    require(commit is not None, "The E recording should trigger a replacement")
    sums, counts, high = map(np.stack, zip(*snapshots, strict=True))
    added = np.array([np.count_nonzero(chosen[:t] != Q.REFUSE) for t in ticks])
    np.testing.assert_array_equal(counts.sum(1)-counts[0].sum(), added)
    return dict(ticks=np.array(ticks, np.int64), chosen=chosen, requests=requests, held=held,
                threshold=threshold, similarity=similarity, sums=sums, counts=counts, high=high,
                retire=np.int64(retire), survivor=np.int64(survivor), commit=np.int64(commit))


def updates(prefix, record):
    chosen, held = record["chosen"], record["held"]
    when, slot = int(record["commit"]), int(record["retire"])
    require(when >= 32 and np.all(held[when-32:when-1]) and not held[when-1:].any()
            and (chosen[held] == Q.REFUSE).all() and chosen[when-1] == slot,
            "Invalid commitment or premature assignment")
    # Pending observations may count toward continuity only for the newly committed writer.
    written = Q.writes(prefix, chosen, 3)
    post = chosen[when-1:]
    written[when-1:] = Q.writes(np.full(31, slot, np.uint8), post, 3)
    require((written[held] == 3).all() and written[when-1] == slot, "Unexpected hold or reset")
    return written


def recycled(initial, base, ids, slot):
    v, m, c = (a.copy() for a in initial)
    v[slot] = base["weights"].numpy()[ids]
    m[slot] = base["moments"].numpy()[:, ids]
    c[slot] = base["updates"]
    return v, m, c


def checkpoints(folder, ids, inherited, reset, written, ticks, when):
    require(np.all(written[:when-1] == 3) and when == 32, "Expected a clean opening collision")
    states = {}
    previous = reset
    for t in ticks:
        if t < when:
            expected, clocks = inherited, inherited[2]
        else:
            expected = previous
            clocks = reset[2]+np.bincount(written[:t], minlength=4)[:3]
        with np.load(folder/f"{t}.npz") as f:
            states[t] = P.snapshot(f, ids, clocks, expected)
        if t >= when:
            previous = states[t]
    return states


def paired(states, records, writes, losses):
    """Check the identical E optimization path independent of recycled slot number."""
    def canonical(idx, r):
        maps = np.array([0, 1, 0, 3], np.uint8)
        maps[int(r["retire"])] = 2
        return maps[idx]

    a, b = ARMS
    x, y = records[a], records[b]
    require(x["retire"] == y["survivor"] and y["retire"] == x["survivor"]
            and x["commit"] == y["commit"], "Not a reversed control")
    for k in ("requests", "held", "threshold", "similarity"):
        np.testing.assert_array_equal(x[k], y[k], strict=True)
    np.testing.assert_array_equal(canonical(writes[a], x), canonical(writes[b], y), strict=True)
    np.testing.assert_array_equal(losses[a], losses[b], strict=True)
    for t in states[a]:
        if t >= x["commit"]:
            for v, w in zip(states[a][t], states[b][t], strict=True):
                np.testing.assert_array_equal(v[x["retire"]], w[y["retire"]], strict=True)
    for w in Y.WORLDS:
        ix, iy = x[w+"_route"][1:], y[w+"_route"][1:]
        np.testing.assert_array_equal(canonical(ix, x), canonical(iy, y), strict=True)


def summarize(rows, states, record, writes, ticks):
    chosen = record["chosen"]
    rejected = (chosen == Q.REFUSE) & ~record["held"]
    for t in ticks:
        row = rows[str(t)]
        row.update(A.changes(states[t], states[0]))
        row["writes"] = np.bincount(writes[:t], minlength=4)[:3].tolist()
        row["proposals"] = np.bincount(chosen[:t], minlength=3)[:3].tolist()
        row["refusals"] = int(rejected[:t].sum())
        row["held"] = int(record["held"][:t].sum())
        row["skipped"] = t-sum(row["writes"])
        row["paused"] = row["skipped"]-row["held"]-row["refusals"]
        pct = row["Key"]["pct"]
        row["drop"] = {k: rows["0"]["Key"]["pct"][k]-pct[k] for k in ("A", "D", "Discs", "poison")}
        row["failed"] = Y.floors(pct)
        row["passed"] = not row["failed"]
    six, last = rows["6000"], rows[str(ticks[-1])]
    passed = rows["3000"]["passed"] or six["passed"]
    near = not set(six["failed"]).difference({"E"}) and six["Key"]["pct"]["E"] >= 60
    failed = [t for t in ticks if t >= 24000 and not rows[str(t)]["passed"]]
    result = {k: last[k] for k in ("writes", "proposals", "refusals", "held", "skipped", "paused")}
    result.update(rows=rows, failed=failed, passed_early=passed, proceed=passed or near,
                  sustained=ticks[-1] == 48000 and not failed, retire=int(record["retire"]),
                  survivor=int(record["survivor"]), commit=int(record["commit"]),
                  requests=int(record["requests"].sum()), longest_refusal=C.longest(rejected))
    return result


def decision(results, end):
    proceed = any(results[a]["proceed"] for a in ARMS)
    require(end == 6000 or (end == 48000 and proceed), "Paired continuation gate failed")
    return dict(arms=results, end=end, proceed=proceed, advance=any(results[a]["sustained"] for a in ARMS))


def audit(out, vision, discs, start, letter, parent, cal, workers, replay, arms):
    require(workers > 0 and sorted(arms) == sorted(ARMS), "Both comparison arms required")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with np.load(out/arms[0]/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, 48000), "Unexpected horizon")
    ticks = tuple(t for t in C.SAVES if t <= end)
    snapshots = tuple(t for t in C.SNAPSHOTS if t <= end)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    initial, old = Q.resume(start, ids)
    digest = A.digest(start/"Steady"/"240000.npz")
    report = calibration(out, start, old, initial, F.initial(vision), base, ids)
    print("Verified calibration including every usable peer probe", report, flush=True)
    data = Q.arrays(letter, B.LETTER)
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Changed calibration bound")
    flags = data["loss"][:end].sum(1) > bounds["thresholds"]["Maximum"]
    cases, histories, etruth = B.questions(parent, model)
    np.testing.assert_allclose(np.load(out/"letter_keys.npy"), cases["E"], atol=1e-10, rtol=1e-10, strict=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
    states, records, writes, losses, devices = {}, {}, {}, {}, {}
    for arm in arms:
        folder = out/arm
        a, b = report["retire"], report["survivor"]
        if arm == "Higher":
            a, b = b, a
        keys = A.features(data["clips"][:end+28], end)
        record = records[arm] = route(keys, flags, old, ticks, a, b)
        B.selection(folder, cases, record)
        writes[arm] = updates(old["chosen"], record)
        losses[arm], devices[arm] = B.trace(folder, arm, source, digest, data["frames"], writes[arm], ticks, 3)
        reset = recycled(initial, base, ids, a)
        states[arm] = checkpoints(folder, ids, initial, reset, writes[arm], snapshots, record["commit"])
        print(arm, "Verified retirement, all assignments and clocks", flush=True)
        if replay:
            # Held windows never step an optimizer, so start replay at the reset values.
            after_reset = {**states[arm], 0: reset}
            Q.replay_first(codec, net, base, ids, data["frames"], writes[arm], losses[arm], after_reset)
            print(arm, "Independent replay matched at 500 and 1000", flush=True)
    require(len(set(devices.values())) == 1, "Expected identical device type")
    paired(states, records, writes, losses)
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth["E"] = etruth
    decoded = B.predictions(out, letter, model, base, ids, states, ticks, histories, workers)
    results = {}
    for arm in arms:
        rows = B.readings(out/arm, ticks, states[arm], records[arm], decoded, truth)
        results[arm] = summarize(rows, states[arm], records[arm], writes[arm], ticks)
        print(arm, {k: v for k, v in results[arm].items() if k != "rows"}, flush=True)
    result = decision(results, end)
    result.update(device=devices[arms[0]], resume_sha256=digest, calibration=report, unfamiliar=int(flags.sum()))
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "start", "letter", "parent", "cal"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--arms", nargs="+", required=True, choices=ARMS)
    audit(**vars(p.parse_args()))
