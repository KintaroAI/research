"""Task 00351. Audit continuing a full bank and returning one skill to the reference."""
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
import competition_check as C
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import fourth_check as J
import packed_check as P
import radiusread_check as D
import return_check as R
import spread_check as S
import synapse_check as Y
import transition_check as T
import twokeys_check as K
import unbroken_check as U
import vectors_check as V
import veto_check as Q
import writer_check as W

ARMS = ("Full", "Cede")
PAST = 48000
WORLDS = (*Y.WORLDS, "Breakout")
TRACE = "ee77ce153e2511dd00c39e91e2c30f966035beac96161afa548e0b1e429f8f14"
BLOCKS = "a8d491140fb4f0710cd6eafd56ca9fb8b7ebc287fefad347b10c3589a8adba86"
VISIBLE = "e7e16dfc571d1c6684be1c178912ac3f5cb7dc4fd0e82d32108dd9e8a0d582b2"
STORED = "4735e63f4e73fc2832ac8b3725af33590fe2f0db9832973d0948ea010a069a32"
PENDING = "1849c448760d749aae69f09662b353045da6e7687d23d7c9729364680a4e133c"
COURT_KEYS = "98c60206f83ddbebbf9bcf2d1770923933c241b1bf1a6c1a365cdedea6c94fca"


@torch.inference_mode()
def recording(out, previous, court, model, base):
    past = Q.arrays(previous, {"frames": H.MOVIE})["frames"]
    ref = Q.arrays(court, Q.COURT)
    actual = {}
    for k, old in ref.items():
        new = actual[k] = np.load(out/f"{k}.npy", mmap_mode="r")
        require(new.shape == old.shape, f"Wrong {k} dimensions")
        np.testing.assert_array_equal(new[31:], old[31:], strict=True)
    frames, clips, loss = (actual[k] for k in ("frames", "clips", "loss"))
    np.testing.assert_array_equal(frames[:31], past[-31:], strict=True)
    with np.load(court/"stream.npz") as expected, np.load(out/"stream.npz") as current:
        require(set(current) == {"success"}, "Incorrect event archive")
        np.testing.assert_array_equal(expected["success"], current["success"], strict=True)
    # All new four-frame codes and frozen prediction costs are in the opening batches.
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    ix = np.arange(384)[:, None]+np.arange(4)
    np.testing.assert_array_equal(model.codes(torch.from_numpy(frames[ix]))[:, 0].numpy(),
                                  clips[:384], strict=True)
    U.probe_batch(model, frames[:95], clips[:92], loss[:64], np.empty((64, 4096)), 0)
    return frames, clips, loss


def inherit(fresh, ids):
    folder = fresh/"Empty"
    record = E.archived(folder/"selection.npz", D.SIGNATURES["Empty"])
    applied = E.archived(folder/"training.npz", TRACE)["chosen"]
    blocks = E.archived(folder/"blocks.npz", BLOCKS)
    hashes = dict(zip(blocks["tick"].tolist(), blocks["sha256"], strict=True))
    prior = H.ledger(applied, 3)
    require(prior["active"] == 2 and prior["run"] == 944 and prior["pending"] in hashes,
            "Incorrect preceding run")
    start = []
    for name, sha in (("48000", VISIBLE), ("slow_48000", STORED)):
        point = E.archived(folder/f"{name}.npz", sha)
        np.testing.assert_array_equal(point["indices"], ids, strict=True)
        start.append(tuple(point[k] for k in ("values", "moments", "steps")))
    pending = E.archived(folder/"pending_48000.npz", PENDING)
    start.append(tuple(pending[k] for k in ("values", "moments", "step")))
    np.testing.assert_array_equal(H.digest(*start[-1]), hashes[prior["pending"]], strict=True)
    np.testing.assert_array_equal(record["mapping"][-1], [0, 0, 1, 2])
    return record, applied, hashes, start


def available(mapping, counts, high, active):
    """The inherited pair is eligible only while its private slot is dedicated and idle."""
    low = np.flatnonzero(2*high <= counts)
    return (np.array_equal(low, [0, 1]) and mapping[0] == mapping[1] == 0 and
            (mapping[2:] != 0).all() and active != 0)


def route(features, flags, old, last_slot, arm, ticks):
    sums, counts, high, mapping = (old[k][-1].copy() for k in ("sums", "counts", "high", "mapping"))
    snapshots = []
    def save():
        snapshots.append((sums.copy(), counts.copy(), high.copy(), mapping.copy()))
    save()
    n = len(flags)
    require(ticks[0] == 0 and ticks[-1] == n and arm in ARMS, "Wrong route horizon")
    chosen = np.full(n, Q.REFUSE, np.uint8)
    writes = np.full(n, 3, np.uint8)
    similarity, threshold = np.empty((2, n), np.float64)
    requests, held, cede = np.zeros((3, n), bool)
    previous = int(old["chosen"][-1])
    run = int(np.cumprod(old["chosen"][-31:][::-1] == previous).sum())
    waiting = 0
    for t, (x, flag) in enumerate(zip(features, flags, strict=True)):
        key, similarity[t], threshold[t] = B.admit(x, flag, sums, counts, high, previous, True, .05)
        requests[t] = arm == "Cede" and flag and key == Q.REFUSE and available(mapping, counts, high, last_slot)
        waiting = waiting+1 if requests[t] else 0
        if waiting == 32:
            cede[t] = True
            for arr in (sums, counts, high):
                arr[0] += arr[1]
                arr[1] = 0
            mapping[0], mapping[1] = 3, 0
            key, run = 1, 32
        else:
            held[t] = bool(requests[t])
            run = (run+1 if previous == key else 1) if key != Q.REFUSE else 0
        previous = chosen[t] = key
        if key != Q.REFUSE and mapping[key] != 3:
            sums[key] += x
            counts[key] += 1
            high[key] += flag
            if run >= 32:
                writes[t] = mapping[key]
        last_slot = int(writes[t])
        if t+1 in ticks:
            save()
    sums, counts, high, mapping = map(np.stack, zip(*snapshots, strict=True))
    return dict(ticks=np.asarray(ticks, np.int64), sums=sums, counts=counts, high=high, mapping=mapping,
                chosen=chosen, writes=writes, threshold=threshold, similarity=similarity, requests=requests,
                held=held, cede=cede)


def lookup(record, cases):
    """Nearest occupied center, with weak specialist reads going to the low-error slot."""
    for w in WORLDS:
        choices = []
        for sums, count, high, slots in zip(*(record[k] for k in ("sums", "counts", "high", "mapping")),
                                             strict=True):
            norm = np.linalg.norm(sums.astype(np.float64), axis=1)
            require((norm > 0).all() and (count > 0).all(), "Unexpected vacant key")
            score = cases[w] @ sums.T / norm
            best = score.argmax(1)
            rare = high*2 > count
            fallback = np.unique(slots[~rare])
            require(len(fallback) == 1, "Missing shared reference")
            limit = np.where(count < 32, .5, np.maximum(.5, norm/count-.05))
            use = rare[best] & (score.max(1) < limit[best])
            read = slots[best]
            read[use] = fallback[0]
            choices.append(read)
        record[w+"_route"] = np.stack(choices)


def trace(folder, source, resume, ticks, movie, record):
    expected = dict(arm=folder.name, source=source, source_arm="Empty", seed=334, block=H.BLOCK,
                    saves=list(ticks), resume_sha256=resume, private=15808, shared=2683392, lr=A.LR)
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"device", "torch", "cuda"}
            and all(info[k] == v for k, v in expected.items()), "Different settings")
    K.selection(folder/"selection.npz", record)
    writes = record["writes"]
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Wrong update fields")
        raw = hashlib.sha256(movie[:len(writes)+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(raw, np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], writes, strict=True)
        costs = f["losses"]
    require(costs.shape == (len(writes), 2) and costs.dtype == np.float32 and np.isfinite(costs).all()
            and (costs[writes == 3] == -1).all() and (costs[writes < 3] >= 0).all(), "Bad write trace")
    return costs, info["device"]


def release(record):
    events = np.flatnonzero(record["cede"])+1
    require(len(events) <= 1, "Slot released twice")
    return int(events[0]) if len(events) else None


def joined_blocks(folder, before, old, writes):
    plan = H.ledger(np.r_[before, writes], 3)
    current = plan["tick"] > PAST
    ticks = plan["tick"][current]-PAST
    with np.load(folder/"blocks.npz") as f:
        require(set(f) == {"tick", "slot", "sha256"}, "Wrong pending block fields")
        np.testing.assert_array_equal(f["tick"], ticks, strict=True)
        np.testing.assert_array_equal(f["slot"], plan["slot"][current], strict=True)
        hashes = f["sha256"]
    require(hashes.shape == (len(ticks), 32) and hashes.dtype == np.uint8, "Invalid state digest")
    return old | dict(zip((ticks+PAST).tolist(), hashes, strict=True))


def clocks(applied, initial_step, reset):
    plan = H.ledger(applied, 3)
    status = plan["status"]
    confirmed = np.bincount(applied[status == H.STORED], minlength=3)
    if reset is not None and len(applied) >= reset:
        require(applied[reset-1] == 0 and applied[reset-2] == 3, "Reset during a live run")
        confirmed[0] = ((status[reset-1:] == H.STORED) & (applied[reset-1:] == 0)).sum()
        if not confirmed[0]:
            plan["confirmed"][0] = None
    slow = confirmed+int(initial_step)
    live = slow+np.bincount(applied[status == H.LIVE], minlength=3)
    return plan, slow, live


def snapshots(folder, ticks, ids, reference, before, opening, writes, hashes, reset):
    joined = np.r_[before, writes]
    snapshot_reset = PAST+reset if reset is not None else None
    visible, slow, pending = {}, {}, {}
    for t in ticks:
        plan, stored, live = clocks(joined[:PAST+t], reference[2], snapshot_reset)
        visible[t] = H.state(folder/f"{t}.npz", ids, live)
        slow[t] = H.state(folder/f"slow_{t}.npz", ids, stored)
        pending[t] = H.pending_state(folder/f"pending_{t}.npz", len(ids), plan, stored, hashes)
        for j, when in enumerate(plan["confirmed"]):
            if when is None:
                T.equal_state(H.row(slow[t], j), reference)
            else:
                np.testing.assert_array_equal(H.digest(*H.row(slow[t], j)), hashes[when], strict=True)
            if j != plan["active"]:
                T.equal_state(H.row(visible[t], j), H.row(slow[t], j))
        if plan["pending"] == PAST+t:
            T.equal_state(H.row(visible[t], plan["active"]), pending[t])
    for branch, old in zip((visible, slow, pending), opening, strict=True):
        T.equal_state(branch[0], old)
    return visible, slow, pending


def replay_prefix(codec, net, base, ids, reference, before, opening, movie, writes, costs, saved,
                  hashes, reset):
    """Use ordinary per-parameter AdamW and include the incoming unconfirmed tail."""
    visible, slow, pending = saved
    joined = np.r_[before, writes[:1000]]
    prior = H.ledger(before, 3)
    history = {prior["pending"]: opening[2]}

    def committed(j, t, when):
        if j == 0 and reset is not None and t >= reset and (when is None or when < PAST+reset):
            return reference
        if when in history:
            return history[when]
        require(when == prior["confirmed"][j], "Unaccounted promotion")
        return H.row(opening[1], j)

    for a, b, j in H.spans(writes[:1000], 3):
        if not a and j == prior["active"]:
            state = H.row(opening[0], j)
        else:
            first = H.ledger(joined[:PAST+a], 3)["confirmed"][j]
            state = committed(j, a+1, first)
        stops = {t-PAST for t in hashes if PAST+a < t <= PAST+b} | {b}
        if a < 500 <= b:
            stops.add(500)
        lo = a
        for hi in sorted(stops):
            v, m, loss = P.replay(codec, net, base, ids, state, movie[lo:hi+31].copy(), A.LR)
            np.testing.assert_array_equal(loss, costs[lo:hi], strict=True)
            state = history[PAST+hi] = v, m, np.int64(state[2]+hi-lo)
            if PAST+hi in hashes:
                np.testing.assert_array_equal(H.digest(*state), hashes[PAST+hi], strict=True)
            lo = hi
    plan = H.ledger(joined[:PAST+500], 3)
    for j, when in enumerate(plan["confirmed"]):
        expected = committed(j, 500, when)
        T.equal_state(H.row(slow[500], j), expected)
        T.equal_state(H.row(visible[500], j), history[PAST+500] if j == plan["active"] else expected)
    if plan["pending"] is not None:
        T.equal_state(pending[500], history[plan["pending"]])


def predictions(out, fresh, model, base, ids, reference, histories, court, targets,
                views, ticks, resets, workers):
    inputs = C.probes(model, histories)
    inputs["Breakout"] = J.probes(model, court)["Breakout"]
    paths, private = {}, {}
    for arm, branch in views.items():
        for t in ticks:
            values = list(branch[t][0])
            if resets[arm] is not None and t >= resets[arm]:
                values.append(reference[0])
            names = [Q.fingerprint(x) for x in values]
            paths[arm, t] = names
            private.update(zip(names, values, strict=True))
    directory = out/"forecasts"
    require({p.stem for p in directory.glob("*.npz")} == set(private), "Wrong forecast inventory")
    cache = threading.local()

    @torch.no_grad()
    def check(token):
        if not hasattr(cache, "model"):
            cache.model = copy.deepcopy(model)
        params = base["weights"].index_copy(0, torch.from_numpy(ids), torch.from_numpy(private[token]))
        cpu = V.predict_cpu(cache.model, inputs, params)
        with np.load(directory/f"{token}.npz") as f:
            data = dict(f)
        bk = "Breakout"
        cost, pixels, sample = (data.pop(bk+k) for k in ("_loss", "_pixels", "_sample"))
        if token in paths[ARMS[0], 0] or token == Q.fingerprint(reference[0]):
            with np.load(fresh/"forecasts"/f"{token}.npz") as old:
                require(set(data) == set(old), "Wrong parent predictions")
                for k, x in data.items():
                    np.testing.assert_array_equal(x, old[k], strict=True)
        ii, error, expected = cpu.pop(bk)
        decoded = Y.decode(data, cpu, token[:12])
        require(cost.shape == (1024, 2) and cost.dtype == np.float32 and (cost >= 0).all()
                and np.isfinite(cost).all() and pixels.shape == (1024, 64, 64) and pixels.dtype == np.uint8
                and sample.shape == (1, 8, 64, 64), "Invalid court forecasts")
        np.testing.assert_array_equal(sample[:, 7], pixels[:1], strict=True)
        V.check_candidates(dict(Discs_loss=cost[None], Discs_pixels=pixels[None], Discs_sample=sample[None]),
                           {"Discs": (ii, error[None], expected[None])}, "Court_"+token[:12])
        decoded[bk] = (cost.sum(1), J.detect(pixels, targets, {}))
        return decoded

    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        decoded = dict(zip(private, pool.map(check, private), strict=True))
    return {key: [decoded[k] for k in names] for key, names in paths.items()}


def scores(slots, key, truth, copied):
    n = len(slots)
    results = Y.scores(slots, {w: key[w] for w in Y.WORLDS}, truth)
    answers = np.stack([s["Breakout"][1] for s in slots])
    routes = dict(Key=key["Breakout"], Auto=np.stack([s["Breakout"][0] for s in slots]).argmin(0))
    for j, name in enumerate(Q.FORCED[:n]):
        routes[name] = np.full(1024, j, int)
    for method, ix in routes.items():
        results[method]["choice"]["Breakout"] = np.bincount(ix, minlength=n).tolist()
        results[method].update(Q.court_counts(answers[ix, np.arange(len(ix))]))
    return dict(results, Copy=copied)


def summarize(rows, record, branch, before, ticks):
    writes = record["writes"]
    event = release(record)
    late = [t for t in ticks if t >= 24000]
    failed, ball_failed = [], []
    for t in ticks:
        entry = rows[str(t)]
        key = entry["Key"]
        entry["paddle"] = J.rate(key, "paddle")
        entry["ball"] = J.rate(key, "ball")
        entry["above_copy"] = entry["ball"]-J.rate(entry["Copy"], "ball")
        entry["above_opening"] = entry["ball"]-rows["0"]["ball"]
        entry["cost"] = {k: rows["0"]["Key"]["pct"][k]-x for k, x in key["pct"].items()}
        entry["failed"] = Y.floors(key["pct"])
        entry["passed"] = not entry["failed"] and entry["paddle"] >= 70
        entry["ball_passed"] = min(entry["above_copy"], entry["above_opening"]) >= 2
        if t in late:
            if not entry["passed"]:
                failed.append(t)
            if not entry["ball_passed"]:
                ball_failed.append(t)
        entry.update(A.changes(branch[t], branch[0]))
        plan = H.ledger(np.r_[before, writes[:t]], 3)
        entry.update(H.counts(plan["status"][PAST:]), active=plan["active"], run=plan["run"],
                     writes=np.bincount(writes[:t], minlength=4).tolist())
    six = rows["6000"]
    proceed = event is not None and event <= 6000 and not six["failed"] and six["paddle"] >= 40
    sustained = len(late) == 7 and not failed
    advance = sustained and event is not None
    status = plan["status"][PAST:]
    return dict(rows=rows, cede=event, proceed=proceed, advance=advance, sustained=sustained, failed=failed,
                ball_failed=ball_failed, full=advance and not ball_failed,
                mixed=H.counts(status[:31]), pure=H.counts(status[31:]), **H.counts(status),
                writes=rows[str(ticks[-1])]["writes"], refusals=int((record["chosen"] == Q.REFUSE).sum()),
                requests=int(record["requests"].sum()), held=int(record["held"].sum()))


def paired(records, costs, views, ticks, reset):
    # Neither arm should diverge before the transfer.
    stop = len(costs["Full"]) if reset is None else reset-1
    for k in ("chosen", "writes", "similarity", "threshold"):
        np.testing.assert_array_equal(records["Full"][k][:stop], records["Cede"][k][:stop], strict=True)
    np.testing.assert_array_equal(costs["Full"][:stop], costs["Cede"][:stop], strict=True)
    # Check whether any retained specialist ever got different windows. If so,
    # report that separately from reader changes instead of imposing equivalence.
    same = {}
    for j, w in ((1, "D"), (2, "E")):
        indexes = [records[a]["writes"] == j for a in ARMS]
        same[w] = np.array_equal(*indexes)
        if same[w]:
            np.testing.assert_array_equal(*[costs[a][indexes[0]] for a in ARMS], strict=True)
            for t in ticks:
                T.equal_state(*[H.row(views[a][t], j) for a in ARMS])
    return same


def audit(out, vision, discs, fresh, previous, court, veto, letter, parent, cal, workers, replay, arms):
    require(workers > 0 and sorted(arms) == sorted(ARMS), "Expected Full and Cede")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with np.load(out/"Full"/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, 48000), "Unexpected horizon")
    ticks = tuple(t for t in C.SAVES if t <= end)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    reference = base["weights"].numpy()[ids], base["moments"].numpy()[:, ids], np.int64(base["updates"])
    old, before, hashes, opening = inherit(fresh, ids)
    resume = A.digest(fresh/"Empty"/"48000.npz")
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Changed reference calibration")
    frames, clips, losses = recording(out, previous, court, model, base)
    flags = losses[:end].sum(1) > bounds["thresholds"]["Maximum"]
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    cases, histories, etruth = B.questions(parent, model)
    watched, targets = J.open_cases()
    cases["Breakout"] = np.concatenate([S.lag(model.codes(torch.from_numpy(x)).detach().numpy())
                                       for x in np.split(watched, 16)])
    for root, name, digest, w in ((fresh, "letter_keys.npy", D.LETTER_KEYS, "E"),
                                  (veto, "breakout_keys.npy", COURT_KEYS, "Breakout")):
        require(A.digest(root/name) == A.digest(out/name) == digest, "Changed extra keys")
        np.testing.assert_allclose(cases[w], np.load(out/name), rtol=1.e-10, atol=1.e-10, strict=True)
    records, views, costs, devices, resets = {}, {}, {}, {}, {}
    if replay:
        codec, net = V.initial(vision, "cuda")
    for arm in arms:
        folder = out/arm
        keys = A.features(clips[:end+28], end)
        record = records[arm] = route(keys, flags, old, int(before[-1]), arm, ticks)
        lookup(record, cases)
        costs[arm], devices[arm] = trace(folder, source, resume, ticks, frames, record)
        writes = record["writes"]
        resets[arm] = release(record)
        joined = joined_blocks(folder, before, hashes, writes)
        saved = snapshots(folder, ticks, ids, reference, before, opening, writes, joined, resets[arm])
        views[arm] = saved[0]
        print(arm, "Verified opening, assignment, release, steps and promotions", resets[arm], flush=True)
        if replay:
            replay_prefix(codec, net, base, ids, reference, before, opening, frames, writes,
                          costs[arm], saved, joined, resets[arm])
            print(arm, "Independent replay verified first 1000 ticks", flush=True)
    require(len(set(devices.values())) == 1, "Mismatched devices")
    same = paired(records, costs, views, ticks, resets["Cede"])
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth["E"] = etruth
    copied = Q.court_counts(J.detect(watched[:, -1].copy(), targets, {}))
    forecasts = predictions(out, fresh, model, base, ids, reference, histories, watched, targets,
                            views, ticks, resets, workers)
    reports = {}
    for arm in arms:
        rows = {}
        for i, t in enumerate(ticks):
            key = {w: records[arm][w+"_route"][i] for w in WORLDS}
            rows[str(t)] = scores(forecasts[arm, t], key, truth, copied)
            require(rows[str(t)] == json.loads((out/arm/f"score_{t}.json").read_text()),
                    f"Incorrect forecast scores {arm} at {t}")
        reports[arm] = summarize(rows, records[arm], views[arm], before, ticks)
        print(arm, "Cession, failed readings and mixed writes", resets[arm], reports[arm]["failed"],
              reports[arm]["mixed"], flush=True)
    target = reports["Cede"]
    require(end == 6000 or target["proceed"], "Continued despite failed early screen")
    result = dict(arms=reports, end=end, device=devices["Full"], block=H.BLOCK, identical=same,
                  proceed=target["proceed"], advance=target["advance"], full=target["full"])
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "fresh", "previous", "court", "veto", "letter", "parent", "cal"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    audit(**vars(parser.parse_args()))
