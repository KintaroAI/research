"""Task 00348. Verify reordered and variable-duration streams with cold allocation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import bound_check as B
import buffer_check as H
import competition_check as C
import cross_check as X
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import fresh_check as L
import return_check as R
import shift_check as G
import twokeys_check as K
import unbroken_check as U
import vectors_check as V
import veto_check as Q
import writer_check as W

ARMS = ("Fixed", "Shuffled", "Jitter")
SAVES = tuple(sorted((*R.SAVES, 16000)))
WIDTHS = (96, 504, 1400, 2000)


def schedules():
    rng = np.random.default_rng([348, 2])
    latin = np.array([np.roll(np.arange(4), -i)[[0, 1, 3, 2]] for i in range(4)])
    for _ in range(10000):
        squares = []
        for _ in range(3):
            relabel = rng.permutation(4)
            squares.append(relabel[latin][rng.permutation(4)])
        order = np.concatenate(squares).astype(np.uint8)
        edges = order[:-1, -1]*4+order[1:, 0]
        if len(np.unique(edges)) == 11 and not (edges % 5 == 0).any():
            break
    else:
        raise ValueError("No balanced visit order")
    a = order.ravel()
    totals = np.bincount(4*a[:-1]+a[1:], minlength=16)
    require(sorted(totals.tolist()) == [0]*4+[3]+[4]*11, "Wrong transition counts")
    rng = np.random.default_rng([348, 3])
    for _ in range(10000):
        widths = np.stack([rng.permutation(WIDTHS) for _ in range(3)])
        if all(len(np.unique(row)) == 3 for row in widths.T):
            break
    else:
        raise ValueError("No paired widths")
    widths = np.repeat(widths, 4, axis=0).astype(np.int64)
    for w in range(4):
        np.testing.assert_array_equal(np.sort(widths[order == w]), np.repeat(WIDTHS, 3))
    fixed = np.tile(np.arange(4, dtype=np.uint8), (12, 1))
    lengths = np.full((12, 4), 1000, np.int64)
    return dict(Fixed=(fixed, lengths), Shuffled=(order, lengths), Jitter=(order, widths))


def sources():
    successor = C.substitution()
    seen = E.known()
    for seed, n in ((321, 16), (324, 16), (332, 80), (333, 96), (342, 36)):
        for i in range(n):
            b = np.random.default_rng([seed, i, 0]).permutation(16).astype(np.uint8)
            if seed == 333 or (seed == 342 and i % 3 == 2):
                seen.update(X.identity(x) for x in C.orbit(b, successor))
            else:
                seen.add(X.identity(b))
    seen.update(X.identity(b) for b in C.orbit(G.grids(), successor).reshape(-1, 16))
    boards = np.empty((36, 16), np.uint8)
    phase = np.empty(36, np.uint8)
    images = {}
    for i in range(36):
        w = (0, 2, 3)[i % 3]
        b = boards[i] = np.random.default_rng([348, i, 0]).permutation(16).astype(np.uint8)
        phase[i] = np.random.default_rng([348, i, 1]).integers(7)
        pages = C.orbit(b, successor) if w == 3 else X.pages(R.WORLDS[w], b)
        identities = {X.identity(x) for x in pages}
        require(seen.isdisjoint(identities), "Repeated letter board or open-history overlap")
        seen.update(identities)
        images[i//3, w] = G.pixels(pages)[((np.arange(2000)+phase[i])//7) % 16]
    motion = E.motion(np.zeros(24, int), n=500, seed=348).reshape(12000, 64, 64)
    return boards, phase, images, motion


def recording(folder, order, durations, data):
    boards, phase, images, motion = data
    labels = np.repeat(order.ravel(), durations.ravel())
    np.testing.assert_array_equal(np.bincount(labels), [12000]*4)
    np.testing.assert_array_equal(np.bincount(labels[:16000]), [4000]*4)
    expected = dict(boards=boards, phase=phase, labels=labels, order=order, durations=durations)
    with np.load(folder/"stream.npz") as f:
        require(set(f) == set(expected), "Wrong recording fields")
        for k, x in expected.items():
            np.testing.assert_array_equal(f[k], x, strict=True, err_msg=k)
    frames = np.load(folder/"frames.npy", mmap_mode="r")
    require(frames.shape == (48031, 64, 64) and frames.dtype == np.uint8 and not frames[:31].any(),
            "Wrong zero-prefixed movie")
    t, cursor = 31, 0
    for j, (w, duration) in enumerate(zip(order.ravel(), durations.ravel(), strict=True)):
        if w == 1:
            block = motion[cursor:cursor+duration]
            cursor += duration
        else:
            block = images[j//4, w][:duration]
        np.testing.assert_array_equal(frames[t:t+duration], block, strict=True)
        t += duration
    require(cursor == len(motion) and t == len(frames), "Unbalanced motion recording")
    return frames, labels


def observations(folder, movie, widths, model, workers):
    clips, loss = (np.load(folder/f"{k}.npy", mmap_mode="r") for k in ("clips", "loss"))
    require(clips.shape == (48028, 64, 4, 4) and loss.shape == (48000, 2)
            and clips.dtype == loss.dtype == np.float32 and np.isfinite(clips).all()
            and np.isfinite(loss).all() and (loss >= 0).all(), "Invalid reference scores or clips")
    # Independently rerun the original batches on both sides of every mixed-window boundary.
    boundaries = np.r_[0, widths.ravel().cumsum()[:-1], 47999]
    mixed = np.minimum(boundaries[:, None]+[0, 30], 47999)
    @torch.inference_mode()
    def check_clip(j):
        ix = np.arange(j, min(j+384, len(clips)))[:, None]+np.arange(4)
        codes = model.codes(torch.from_numpy(movie[ix]))[:, 0].numpy()
        np.testing.assert_array_equal(codes, clips[j:j+len(codes)], strict=True)

    @torch.inference_mode()
    def check_probe(j):
        U.probe_batch(model, movie[j:j+95], clips[j:j+92], loss[j:j+64], np.empty((64, 4096)), 0)

    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        list(pool.map(check_clip, np.unique(np.r_[mixed.ravel(), len(clips)-1]//384*384)))
        list(pool.map(check_probe, np.unique(mixed//64*64)))
    return clips, loss


def trace(folder, source, ticks, movie, writes):
    expected = dict(arm=folder.name, source=source, source_arm="Base", seed=348, block=H.BLOCK,
                    saves=list(ticks), resume_sha256=source["sha256"], private=15808,
                    shared=2683392, lr=A.LR)
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"device", "torch", "cuda"}
            and all(info[k] == v for k, v in expected.items()), "Wrong training metadata")
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Wrong update fields")
        data = hashlib.sha256(movie[31:len(writes)+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(data, np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], writes, strict=True)
        costs = f["losses"]
    require(costs.shape == (len(writes), 2) and costs.dtype == np.float32 and np.isfinite(costs).all()
            and (costs[writes == 3] == -1).all() and (costs[writes < 3] >= 0).all()
            and (writes[:62] == 3).all(), "Invalid training costs or initial wait")
    return costs, info["device"]


def partition(slots, key, truth, world):
    """Condition scores on disagreement between nearest-key and observed-loss decisions."""
    costs = np.stack([s[world][0] for s in slots])
    auto = costs.argmin(0)
    if world == "Discs":
        hits = np.stack([s[world][1] for s in slots])
        names, width = ("Discs", "poison"), 2
    else:
        hits = np.stack([(s[world][1] == truth[world]).sum(1) for s in slots])[..., None]
        names, width = (world,), 16
    result = dict(total=int(len(key)), disagree=int((key != auto).sum()),
                  transitions=np.bincount(len(slots)*key+auto, minlength=len(slots)**2)
                  .reshape(len(slots), len(slots)).tolist())
    for name, ix in (("same", key == auto), ("different", key != auto)):
        n = int(ix.sum())*width
        part = dict(n=n)
        for method, choices in (("Key", key), ("Auto", auto)):
            correct = hits[choices[ix], np.flatnonzero(ix)].sum(0)
            part[method] = {k: dict(hits=int(x), pct=100*int(x)/n if n else None)
                            for k, x in zip(names, correct, strict=True)}
        result[name] = part
    return result


def diagnostic(rows, record, visible, decoded, truth, ticks):
    for i, t in enumerate(ticks):
        slots = [decoded[Q.fingerprint(v)] for v in visible[t][0]]
        r = rows[str(t)]
        r["readers"] = {}
        for w in R.WORLDS:
            pair = partition(slots, record[w+"_route"][i], truth, w)
            r["readers"][w] = pair
            for method in ("Key", "Auto"):
                for k in pair["same"][method]:
                    correct = sum(pair[j][method][k]["hits"] for j in ("same", "different"))
                    total = pair["same"]["n"]+pair["different"]["n"]
                    require(100*correct/total == r[method]["pct"][k], "Inconsistent conditional score")


def visits(labels, raw, writes, identity):
    """Classify confirmations by their source window, including delayed promotions."""
    boundaries = np.r_[0, 1+np.flatnonzero(np.diff(labels)), len(labels)]
    status = H.ledger(writes, 3)["status"]
    result, by_length = [], {}
    for i, (lo, hi) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        lo, hi = int(lo), int(hi)
        w = R.WORLDS[labels[lo]]
        pure = slice(lo+31, hi)
        mixed = slice(lo if lo else 31, lo+31)
        by_end = H.ledger(writes[:hi], 3)["status"]
        committed = status[pure] == H.STORED
        confirmed = by_end[pure] == H.STORED
        require(np.all(committed[confirmed]), "A committed update was rolled back")
        keys = raw[pure][committed]
        owners = writes[pure][committed]
        wrong_key = int((~np.isin(keys, identity[w]["keys"])).sum())
        wrong_slot = int((~np.isin(owners, identity[w]["slots"])).sum())
        record = dict(world=w, start=lo+1, end=hi, duration=hi-lo, by_end=int(confirmed.sum()),
                      delayed=int(committed.sum()-confirmed.sum()), wrong_key=wrong_key,
                      wrong_slot=wrong_slot, slots=L.count(owners, 3), keys=L.count(keys, 4),
                      mixed=H.counts(status[mixed]), **H.counts(status[pure]))
        result.append(record)
        summary = by_length.setdefault(str(hi-lo), dict(visits=0, zero=0, zero_by_end=0,
                                                       pure=0, mixed=0, wrong_key=0, wrong_slot=0))
        summary["visits"] += 1
        summary["zero"] += int(not committed.any())
        summary["zero_by_end"] += int(not confirmed.any())
        summary["pure"] += record["committed"]
        summary["mixed"] += record["mixed"]["committed"]
        summary["wrong_key"] += wrong_key
        summary["wrong_slot"] += wrong_slot
    require(sum(x["pure"]+x["mixed"] for x in by_length.values()) == int((status == H.STORED).sum()),
            "Missing visit dispositions")
    return result, by_length


def summarize(rows, visible, record, writes, labels, ticks):
    labels = labels[:ticks[-1]]
    raw = record["chosen"]
    slots = L.mapped(raw, record["mapping"][-1])
    result = H.summarize(rows, visible, dict(record, chosen=slots), writes, labels, ticks)
    # The previous checker assumes an E prefix. A stream opening in E counts 31
    # spurious pure E cases there, while each other opening counts 31 mixed ones.
    cold = "E" if labels[0] == 3 else "mixed"
    for k in ("total", "refused"):
        result["coverage"][cold][k] -= 31
    for t in ticks:
        row = rows[str(t)]
        row.update(warmup=min(t, 31), requests=int(record["requests"][:t].sum()),
                   held=int(record["held"][:t].sum()))
        row["refusals"] -= row["warmup"]+row["held"]
    pure = L.pure_windows(labels)
    for i, world in enumerate((*R.WORLDS, "mixed")):
        idx = (pure & (labels == i)) if i < 4 else ~pure & (np.arange(len(labels)) >= 31)
        part = result["coverage"][world]
        part["held"] = int(record["held"][idx].sum())
        part["refused"] -= part["held"]
        require(idx.sum() == part["total"] == part["accepted"]+part["refused"]+part["held"],
                "Inconsistent complete-window counts")
    result["refusals"] = rows[str(ticks[-1])]["refusals"]
    info = L.allocation(record, labels, writes)
    each, by_duration = visits(labels, raw, writes, info["retrieval"])
    correct = {}
    for w in R.WORLDS:
        correct[w] = sum(v["committed"]-v["wrong_slot"] for v in each if v["world"] == w)
    all_worlds = all(correct.values())
    pct = rows["16000"]["Key"]["pct"]
    proceed = min(pct["D"], pct["E"]) >= 30 and pct["Discs"] >= 40
    result.update(**info, visits=each, by_duration=by_duration, pure=sum(x["pure"] for x in by_duration.values()),
                  wrong_key=sum(x["wrong_key"] for x in by_duration.values()),
                  wrong_slot=sum(x["wrong_slot"] for x in by_duration.values()), correct=correct,
                  all_worlds=all_worlds, advance=all_worlds and result["sustained"],
                  proceed=proceed, warmup=31)
    return result


def decision(reports, end):
    proceed = any(reports[a]["proceed"] for a in ARMS)
    require(end == 16000 or proceed, "Continued despite all three missing the screen")
    return dict(arms=reports, end=end, proceed=proceed, advance=all(reports[a]["advance"] for a in ARMS))


def audit(out, previous, parent, cal, letter, vision, discs, workers, replay, arms):
    require(workers > 0 and sorted(arms) == sorted(ARMS), "Expected all three schedules")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with np.load(out/arms[0]/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (16000, 48000), "Unexpected horizon")
    ticks = tuple(t for t in SAVES if t <= end)
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Changed reference calibration")
    base, source = V.original(discs, 960000)
    require(json.loads((letter/"Steady"/"info.json").read_text())["source"] == source,
            "Different frozen base")
    model = F.initial(vision)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    ids = V.expected("Vectors", model.predictor)
    initial = (np.repeat(base["weights"].numpy()[None, ids], 3, axis=0),
               np.repeat(base["moments"].numpy()[:, ids][None], 3, axis=0),
               np.full(3, base["updates"], np.int64))
    cases, histories, etruth = B.questions(parent, model)
    require(A.digest(out/"letter_keys.npy") == A.digest(previous/"letter_keys.npy"), "Different E keys")
    np.testing.assert_allclose(np.load(out/"letter_keys.npy"), cases["E"], atol=1e-10, rtol=1e-10, strict=True)
    empty = dict(sums=np.zeros((1, 4, 4096), np.float32), counts=np.zeros((1, 4), np.int64),
                 high=np.zeros((1, 4), np.int64), mapping=np.full(4, 255, np.uint8))
    if replay:
        codec, net = V.initial(vision, "cuda")
    plan, data = schedules(), sources()
    devices, labels, selectors, writes, visible = {}, {}, {}, {}, {}
    for arm in arms:
        folder = out/arm
        movie, labels[arm] = recording(folder, *plan[arm], data)
        clips, loss = observations(folder, movie, plan[arm][1], model, workers)
        flags = loss[31:end].sum(1) > bounds["thresholds"]["Maximum"]
        keys = A.features(clips[31:end+28], end-31)
        record, writes[arm] = L.route(keys, flags, empty, ticks, "Empty")
        L.lookup(record, cases)
        K.selection(folder/"selection.npz", record)
        selectors[arm] = record
        costs, devices[arm] = trace(folder, source, ticks, movie, writes[arm])
        hashes = H.blocks(folder, writes[arm], 3)
        saved = H.snapshots(folder, ticks, ids, initial, writes[arm], hashes)
        visible[arm] = saved[0]
        print(arm, "Verified inputs, assignment, updates and rollback", record["mapping"][-1], flush=True)
        if replay:
            H.replay_prefix(codec, net, base, ids, initial, movie, writes[arm], costs, saved, hashes)
            print(arm, "Independent replay matched through 1000", flush=True)
    require(len(set(devices.values())) == 1, "Different devices")
    token = Q.fingerprint(initial[0][0])
    E.archived(out/"forecasts"/f"{token}.npz", L.BASE_VIEW)
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth["E"] = etruth
    decoded = R.predictions(out, {a: out/a for a in arms}, model, base, ids, visible, ticks, histories, workers)
    results = {}
    for arm in arms:
        rows = B.readings(out/arm, ticks, visible[arm], selectors[arm], decoded, truth)
        diagnostic(rows, selectors[arm], visible[arm], decoded, truth, ticks)
        results[arm] = summarize(rows, visible[arm], selectors[arm], writes[arm], labels[arm], ticks)
        print(arm, "Allocation times, screen, late failures", results[arm]["allocated"],
              results[arm]["proceed"], results[arm]["failed"], flush=True)
    result = decision(results, end)
    result.update(device=devices[arms[0]], block=H.BLOCK)
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "previous", "parent", "cal", "letter", "vision", "discs"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    audit(**vars(parser.parse_args()))
