"""Audit full and expanding E continuations with static or center-specific admission."""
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
import competition_check as C
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import shift_check as G
import spread_check as S
import synapse_check as Y
import vacant_check as R
import vectors_check as V
import veto_check as Q
import writer_check as W

LETTER = dict(frames=Y.MOVIE,
              clips="6eda23cdbf608aec24cceee54dae4e86033f418554af2563290ceb4f0f4ed4b9",
              loss="53683af718d1bf53bbb68c3c1654c691659aaea1b7b42169aaf219f24e69d7aa")
ARMS = ("Fixed", "Radius", "Spare")


def validate_tolerance(arms, tolerance):
    require(tolerance == 0 or (tuple(arms) == ("Spare",) and tolerance == .05),
            "Only the provisional spare may lower the mature-center cutoff by 0.05")


def admit(x, unusual, sums, counts, high, previous, adaptive, tolerance=0.):
    """Apply admission to the best compatible center before considering the previous writer."""
    compatible = np.flatnonzero((counts > 0) & ((2*high > counts) == unusual))
    limit = .5
    if not len(compatible):
        return Q.REFUSE, -1., limit
    scores = np.full(len(counts), -np.inf)
    for j in compatible:
        scores[j] = np.dot(x, sums[j])/np.linalg.norm(sums[j])
    best = int(scores.argmax())
    if adaptive and unusual and counts[best] >= 32:
        limit = max(limit, np.linalg.norm(sums[best])/counts[best]-tolerance)
    value = scores[best]
    if value < limit:
        return Q.REFUSE, value, limit
    if previous != Q.REFUSE and value-scores[previous] <= .05:
        best = previous
    return best, value, limit


def route(keys, flags, old, ticks, arm, tolerance=0.):
    validate_tolerance((arm,), tolerance)
    require(ticks[0] == 0 and ticks[-1] == len(flags) and np.all(np.diff(ticks) > 0),
            "Incomplete selection schedule")
    free = len(old["counts"][-1])
    spare = arm == "Spare"
    n = free+int(spare)
    sums = np.zeros((n, old["sums"].shape[-1]), np.float64)
    counts, high = np.zeros((2, n), np.int64)
    sums[:free], counts[:free], high[:free] = (old[k][-1] for k in ("sums", "counts", "high"))
    require((counts[:free] > 0).all(), "Missing opening center")
    previous = int(old["chosen"][-1])
    snapshots = [(sums.copy(), counts.copy(), high.copy())]
    chosen = np.empty(len(flags), np.uint8)
    similarity, threshold = np.empty((2, len(flags)), np.float64)
    requests, held = np.zeros((2, len(flags)), bool)
    for i, (x, f) in enumerate(zip(keys, flags, strict=True)):
        slot, similarity[i], threshold[i] = admit(x, f, sums, counts, high, previous,
                                                   arm != "Fixed", tolerance)
        if spare and counts[free] == 0 and slot == Q.REFUSE:
            slot = free
            requests[i] = True
            held[i] = i < 31 or not requests[i-31:i+1].all()
        previous = chosen[i] = slot
        if slot != Q.REFUSE and not held[i]:
            sums[slot] += x
            counts[slot] += 1
            high[slot] += f
        if i+1 in ticks:
            snapshots.append((sums.copy(), counts.copy(), high.copy()))
    sums, counts, high = map(np.stack, zip(*snapshots, strict=True))
    return dict(ticks=np.array(ticks, np.int64), chosen=chosen, similarity=similarity,
                threshold=threshold, requests=requests, held=held, sums=sums, counts=counts, high=high)


@torch.inference_mode()
def questions(parent, model):
    cases = E.archived(parent/"keys.npz", E.KEYS)
    histories, etruth = C.questions(C.substitution())
    cases["E"] = np.concatenate([S.lag(model.codes(torch.from_numpy(G.pixels(h))).numpy())
                                 for h in np.split(histories, 14)])
    return cases, histories, etruth


def selection(folder, cases, record):
    for w in Y.WORLDS:
        record[w+"_route"] = S.classify(cases[w], record["sums"])
    with np.load(folder/"selection.npz") as f:
        require(set(f) == set(record), "Wrong selection archive")
        for name, arr in record.items():
            if arr.dtype == np.float64:
                np.testing.assert_allclose(f[name], arr, atol=1e-10, rtol=1e-10, strict=True, err_msg=name)
            else:
                np.testing.assert_array_equal(f[name], arr, strict=True, err_msg=name)


def trace(folder, arm, source, digest, frames, written, ticks, n):
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm=arm, source=source, resume_sha256=digest, seed=333,
                    saves=list(ticks), private=15808, shared=2683392, lr=A.LR)
    require(set(info) == set(expected) | {"device", "cuda", "torch"}
            and all(info[k] == v for k, v in expected.items()), "Wrong trial settings")
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"sha256", "chosen", "losses"}, "Wrong trace fields")
        np.testing.assert_array_equal(f["chosen"], written, strict=True)
        raw = hashlib.sha256(frames[:len(written)+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(raw, np.uint8), strict=True)
        costs = f["losses"]
    require(costs.shape == (len(written), 2) and costs.dtype == np.float32
            and np.isfinite(costs).all() and (costs[written == n] == -1).all()
            and (costs[written < n] >= 0).all(), "Missing or spurious updates")
    return costs, info["device"]


def predictions(out, letter, model, base, ids, states, ticks, histories, workers):
    """One CPU prediction sample and complete decoding per distinct private vector."""
    inputs = C.probes(model, histories)
    opened = E.archived(letter/"Steady"/"test_0.npz", C.OPENING)
    opened.update(E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA))
    private = {Q.fingerprint(v): v for branch in states.values() for t in ticks for v in branch[t][0]}
    names = [Q.fingerprint(v) for v in next(iter(states.values()))[0][0][:3]]
    directory = out/"forecasts"
    require({p.stem for p in directory.glob("*.npz")} == set(private), "Wrong forecast inventory")
    local = threading.local()

    @torch.no_grad()
    def check(token):
        if not hasattr(local, "model"):
            local.model = copy.deepcopy(model)
        weights = base["weights"].index_copy(0, torch.from_numpy(ids), torch.from_numpy(private[token]))
        cpu = V.predict_cpu(local.model, inputs, weights)
        with np.load(directory/f"{token}.npz") as f:
            saved = dict(f)
        for j, name in enumerate(names):
            if token == name:
                for k, arr in saved.items():
                    np.testing.assert_array_equal(arr, opened[k][j], strict=True, err_msg=k)
        return Y.decode(saved, cpu, token[:12])

    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        return dict(zip(private, pool.map(check, private), strict=True))


def readings(folder, ticks, branch, selector, decoded, truth):
    rows = {}
    for i, t in enumerate(ticks):
        keys = {w: selector[w+"_route"][i] for w in Y.WORLDS}
        slots = [decoded[Q.fingerprint(v)] for v in branch[t][0]]
        row = Y.scores(slots, keys, truth)
        require(row == json.loads((folder/f"score_{t}.json").read_text()), f"{folder.name} score at {t}")
        rows[str(t)] = row
    return rows


def diagnostic(rows, arm):
    """Sanity-check the independently recomputed static diagnostic before combining gates."""
    passed = {}
    for w, expected in (("D", 17579), ("A", 17616), ("Discs", 7504), ("E", 47969)):
        entry = rows[w][arm]
        hits, total = entry["accepted"], rows[w]["total"]
        require(isinstance(hits, int) and 0 <= hits <= total == expected
                and entry["fraction"] == hits/total and entry["pct"] == 100*hits/total,
                f"Invalid static admission counts for {w}")
        passed[w] = entry["fraction"] <= .01 if w == "E" else entry["fraction"] >= .90
    return passed


def summarize(arm, rows, states, selector, writes, ticks, static=None):
    proposals = selector["chosen"]
    n = len(states[0][2])
    for t in ticks:
        r = rows[str(t)]
        r.update(A.changes(states[t], states[0]))
        r["proposals"] = np.bincount(proposals[:t], minlength=n)[:n].tolist()
        r["writes"] = np.bincount(writes[:t], minlength=n+1)[:n].tolist()
        r["skipped"] = t-sum(r["writes"])
        r["refusals"] = int(np.count_nonzero(proposals[:t] == Q.REFUSE))
        r["paused"] = r["skipped"]-r["refusals"]
        r["d_drop"] = rows["0"]["Key"]["pct"]["D"]-r["Key"]["pct"]["D"]
        r["forced_drop"] = rows["0"]["Second"]["pct"]["D"]-r["Second"]["pct"]["D"]
        r["failed"] = Y.floors(r["Key"]["pct"])
        r["passed"] = not r["failed"]
        r["retained"] = (not set(r["failed"]).difference({"E"})
                         and r["d_drop"] <= 2 and r["forced_drop"] <= 2)
        r["acquired"] = "E" not in r["failed"]
    six, last = rows["6000"], rows[str(ticks[-1])]
    result = {k: last[k] for k in ("proposals", "writes", "skipped", "refusals", "paused",
                                   "retained", "acquired")}
    result.update(rows=rows, longest_refusal=C.longest(proposals == Q.REFUSE),
                  first_d_write=R.first(writes == 1),
                  longest_proposals=[C.longest(proposals == j) for j in range(n)])
    if arm == "Spare":
        result.update(R.recruitment(selector, writes))
        passed = rows["3000"]["passed"] or six["passed"]
        near = not set(six["failed"]).difference({"E"}) and six["Key"]["pct"]["E"] >= 60
        proceed = passed or near
        require(ticks[-1] == 6000 or proceed, "Continued despite a failed spare gate")
        failed = [t for t in ticks if t >= 24000 and not rows[str(t)]["passed"]]
        result.update(proceed=proceed, passed_early=passed, failed=failed,
                      sustained=ticks[-1] == 48000 and not failed)
        result["advance"] = result["sustained"]
    else:
        require(ticks[-1] == 6000, "Full bank must stop at 6k")
        tests = diagnostic(static, arm)
        sparse = 100*sum(six["writes"]) <= 6000
        selective = all(tests.values()) and sparse and six["retained"]
        result.update(diagnostic=tests, sparse=sparse, selective=selective, advance=selective)
    return result


def audit(out, vision, discs, start, letter, parent, cal, workers, replay, arms, tolerance=0.):
    validate_tolerance(arms, tolerance)
    require(workers >= 1 and len(set(arms)) == len(arms), "Invalid arm or worker count")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with np.load(out/arms[0]/"training.npz") as f:
        end = len(f["chosen"])
    require(end == 6000 or (end == 48000 and list(arms) == ["Spare"]), "Unexpected horizon")
    ticks = tuple(t for t in C.SAVES if t <= end)
    snapshots = tuple(t for t in C.SNAPSHOTS if t <= end)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    inherited, old = Q.resume(start, ids)
    digest = A.digest(start/"Steady"/"240000.npz")
    data = Q.arrays(letter, LETTER)
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Changed calibration")
    flags = data["loss"][:end].sum(1) > bounds["thresholds"]["Maximum"]
    cases, histories, etruth = questions(parent, model)
    np.testing.assert_allclose(np.load(out/"letter_keys.npy"), cases["E"], atol=1e-10, rtol=1e-10, strict=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
    states, records, writes, devices = {}, {}, {}, {}
    for arm in arms:
        folder = out/arm
        initial = R.append_private(inherited, base, ids) if arm == "Spare" else inherited
        n = len(initial[2])
        keys = A.features(data["clips"][:end+28], end)
        records[arm] = route(keys, flags, old, ticks, arm, tolerance)
        selection(folder, cases, records[arm])
        writes[arm] = Q.writes(old["chosen"], records[arm]["chosen"], n)
        costs, devices[arm] = trace(folder, arm, source, digest, data["frames"], writes[arm], ticks, n)
        states[arm] = Q.checkpoints(folder, ids, initial, writes[arm], snapshots)
        print(arm, "Verified every proposal, assigned update and optimizer clock", flush=True)
        if replay:
            Q.replay_first(codec, net, base, ids, data["frames"], writes[arm], costs, states[arm])
            print(arm, "Independent replay matched at 500 and 1000", flush=True)
    require(len(set(devices.values())) == 1, "Expected identical device type")
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth["E"] = etruth
    decoded = predictions(out, letter, model, base, ids, states, ticks, histories, workers)
    static = None
    if set(arms).difference({"Spare"}):
        static = json.loads((out/"diagnostic.json").read_text())["results"]
    results = {}
    for arm in arms:
        rows = readings(out/arm, ticks, states[arm], records[arm], decoded, truth)
        results[arm] = summarize(arm, rows, states[arm], records[arm], writes[arm], ticks, static)
        print(arm, {k: v for k, v in results[arm].items() if k != "rows"}, flush=True)
    result = dict(arms=results, end=end, device=devices[arms[0]], resume_sha256=digest,
                  unfamiliar=int(flags.sum()), advance=any(r["advance"] for r in results.values()),
                  proceed=any(r.get("proceed", False) for r in results.values()))
    if tolerance:
        result["tolerance"] = tolerance
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "start", "letter", "parent", "cal"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--arms", nargs="+", required=True, choices=ARMS)
    p.add_argument("--tolerance", type=float, default=0., choices=(0., .05))
    audit(**vars(p.parse_args()))
