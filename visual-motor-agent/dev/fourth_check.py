"""Task 00334. Verify a 48k watched court continuation of vm317."""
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
import cadence_tape as tapes
import competition_check as C
import cross_check as X
import cross_discs
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import shift_check as G
import spread_check as S
import unbroken_check as U
import vectors_check as V
import wm_measures as M
import writer_check as W


SAVES, N = C.SAVES, C.N
OPEN = (1001, 3001, 3002, 3003)
HISTORY = "db9034fe3168ac631b9a0e122846505bb5b14a09ab6c489493378e19ff41e080"
KINDS = ("ball", "paddle")


def recording(out, start):
    previous = np.load(start/"frames.npy", mmap_mode="r")
    require(hashlib.sha256(previous).hexdigest() == C.PREVIOUS, "Wrong vm317 recording")
    frames = np.load(out/"frames.npy", mmap_mode="r")
    require(frames.shape == (N+31, 64, 64) and frames.dtype == np.uint8, "Wrong movie layout")
    np.testing.assert_array_equal(frames[:31], previous[-31:], strict=True)
    cfg = tapes.make_config(tapes.environments()["court"], auto_reset=True)
    world = tapes.make_world(1, cfg, seed=334)
    success = np.zeros(N, bool)
    action = np.zeros((1, 3))
    rebuilt = hashlib.sha256(world.observe()["image"][0, ..., 0].tobytes())
    for t in range(1, N):
        x, _, _, info = world.step(action)
        success[t] = info["success"][0]
        rebuilt.update(x["image"][0, ..., 0].tobytes())
    require(hashlib.sha256(frames[31:]).digest() == rebuilt.digest(), "Court stream mismatch")
    with np.load(out/"stream.npz") as f:
        require(set(f) == {"success"}, "Unexpected stream fields")
        np.testing.assert_array_equal(success, f["success"], strict=True)
    return frames


def open_cases():
    """Generate only open seeds. Keep target masks separate from visible histories."""
    histories = np.empty((1024, 24, 64, 64), np.uint8)
    targets = []
    for seed, rows in zip(OPEN, np.split(histories, 4), strict=True):
        court = M.Exam(tapes.environments()["court"], seed=seed)
        e = np.repeat(np.arange(16), 16)
        t = np.tile(200+125*np.arange(16), 16)
        rows[:] = court.frames[e[:, None], t[:, None]+np.arange(-23, 1)]
        target = court.things(e, t+8)
        require(tuple(obj["kind"] for obj in target) == KINDS and M.HOLD == 2, "Wrong court metric")
        targets.append(target)
    require(hashlib.sha256(histories).hexdigest() == HISTORY, "Wrong open histories")
    return histories, targets


@torch.inference_mode()
def route(out, parent, old, model, frames, limit, history):
    clips = np.load(out/"clips.npy", mmap_mode="r")
    loss = np.load(out/"loss.npy")
    require(clips.shape == (N+28, 64, 4, 4) and clips.dtype == np.float32
            and np.isfinite(clips).all(), "Invalid clips")
    require(loss.shape == (N, 2) and loss.dtype == np.float32 and np.isfinite(loss).all()
            and (loss >= 0).all(), "Invalid frozen probe errors")
    for offset in np.unique(np.array(C.SNAPSHOTS)//384*384):
        ids = np.arange(offset, min(offset+384, len(clips)))[:, None]+np.arange(4)
        predicted = model.codes(torch.from_numpy(frames[ids]))[:, 0].numpy()
        np.testing.assert_array_equal(predicted, clips[offset:offset+len(ids)], strict=True)
    for a in np.unique(np.minimum(C.SNAPSHOTS, N-1)//64*64):
        U.probe_batch(model, frames[a:a+95], clips[a:a+92], loss[a:a+64], np.empty((64, 4096)), 0)
    flags = loss.sum(1) > limit
    record = A.continue_router(A.features(clips, N), flags, old, old["high"][-1], SAVES)
    cases = E.archived(parent/"keys.npz", E.KEYS)
    cases["Breakout"] = np.concatenate([S.lag(model.codes(torch.from_numpy(x)).numpy())
                                        for x in np.split(history, 16)])
    for w in (*S.WORLDS, "Breakout"):
        choices = S.classify(cases[w], record["sums"])
        if w != "Breakout":
            np.testing.assert_array_equal(choices[0], old[w+"_route"][-1], strict=True)
        record[w+"_route"] = choices
    for path in (out/"routing.npz", out/"Steady"/"selection.npz"):
        with np.load(path) as f:
            require(set(f) == set(record), "Incorrect route fields")
            for k, x in record.items():
                if k == "sums":
                    np.testing.assert_allclose(f[k], x, strict=True, rtol=1.e-10, atol=1.e-10)
                else:
                    np.testing.assert_array_equal(f[k], x, strict=True, err_msg=k)
    return record, flags


def training(folder, frames, written, source, resume):
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm="Steady", source=source, resume_sha256=resume, seed=334, saves=list(SAVES),
                    private=15808, shared=2683392, lr=A.LR)
    require(set(info) == set(expected) | {"device", "cuda", "torch"}
            and all(info[k] == v for k, v in expected.items()), "Wrong trial metadata")
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Unexpected training fields")
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(hashlib.sha256(frames).digest(), np.uint8),
                                      strict=True)
        np.testing.assert_array_equal(f["chosen"], written, strict=True)
        costs = f["losses"]
    A.C.validate_costs(costs, written)
    return costs, info["device"]


def flags_for(eligible, shift, gain):
    """A detected but displaced object is neither a hit nor a missing detection."""
    detected = gain > 0
    hit = eligible & detected & ((shift**2).sum(1) <= 4)
    return np.column_stack((eligible, hit, eligible & ~detected))


def detect(images, targets, cache):
    token = hashlib.sha256(images).digest()
    if token not in cache:
        counts = np.empty((len(images), 2, 3), bool)
        for x, objects, rows in zip(np.split(images, 4), targets, np.split(counts, 4), strict=True):
            for j, obj in enumerate(objects):
                rows[:, j] = flags_for(obj["ok"], *M.locate(x, obj))
        cache[token] = counts
    return cache[token]


def totals(data, choice=None):
    if choice is None:
        selected, counts = data, []
    else:
        require(choice.dtype == np.uint8 and (choice < 3).all() and choice.shape == (data.shape[1],),
                "Invalid Breakout choices")
        selected = data[choice, np.arange(len(choice))]
        counts = np.bincount(choice, minlength=3).tolist()
    out = dict(choice=counts)
    for kind, values in zip(KINDS, selected.sum(0), strict=True):
        n, hits, misses = map(int, values)
        require(n > 0 and hits+misses <= n, "Invalid eligible count")
        out[kind] = dict(n=n, hits=hits, misses=misses)
    return out


def extra(folder, t, route, targets, cache, copied, forecasts):
    path = folder/f"extra_{t}.npz"
    with np.load(path) as f:
        require(set(f) == {"Breakout_"+k for k in ("sample", "pixels", "choice", "loss")},
                "Wrong Breakout forecast fields")
        loss, chosen, sample, images = (f["Breakout_"+k] for k in ("loss", "choice", "sample", "pixels"))
    require(loss.shape == (3, 1024, 2) and loss.dtype == np.float32 and (loss >= 0).all()
            and np.isfinite(loss).all(), "Wrong Breakout evidence")
    require(images.shape == (3, 1024, 64, 64) and images.dtype == np.uint8
            and sample.shape == (3, 1, 8, 64, 64) and sample.dtype == np.uint8, "Wrong Breakout images")
    np.testing.assert_array_equal(chosen, loss.sum(-1).argmin(0).astype(np.uint8), strict=True)
    np.testing.assert_array_equal(sample[:, :, 7], images[:, :1], strict=True)
    # The existing +8 verifier uses the Discs field names for a one-history sample.
    alias = dict(Discs_loss=loss, Discs_pixels=images, Discs_sample=sample)
    V.check_candidates(alias, {"Discs": forecasts}, f"Breakout_{t}")
    decoded = np.stack([detect(x, targets, cache) for x in images])
    expected = dict(Key=totals(decoded, route), Auto=totals(decoded, chosen), Copy=copied)
    for j, name in enumerate(("First", "Second", "Third")):
        expected[name] = totals(decoded, np.full(1024, j, np.uint8))
    require(json.loads(path.with_suffix(".json").read_text()) == expected, f"Breakout recount at {t}")
    return expected


@torch.inference_mode()
def probes(model, history):
    ids = (128*np.arange(7)[:, None]+np.array([0, 17, 32, 49, 64, 81, 96, 113])).ravel()
    motion = (256*np.arange(4)[:, None]+np.arange(0, 256, 17)).ravel()
    cases = {w: (ids, G.pixels(X.letters(w)[0].reshape(896, 24, 16)[ids])) for w in ("A", "D")}
    cases.update(Discs=(motion, cross_discs.cases()[0][motion]), Breakout=(motion, history[motion]))
    inputs = {}
    for w, (ii, frames) in cases.items():
        x = torch.from_numpy(frames)
        inputs[w] = (ii, model.codes(x[:, :16]), model.codes(x[:, 16:]),
                     x[:, 16:].double()/255, model.codes(x))
    return inputs


def readings(folder, model, base, ids, states, selector, history, targets, workers):
    inputs = probes(model, history)
    truth, decoded, court = W.targets(), {}, {}
    copied = totals(detect(history[:, -1].copy(), targets, court))
    local = threading.local()

    @torch.no_grad()
    def predict(values):
        if not hasattr(local, "model"):
            local.model = copy.deepcopy(model)
        weights = base["weights"].index_copy(0, torch.from_numpy(ids), torch.from_numpy(values))
        return V.predict_cpu(local.model, inputs, weights)

    def read(t):
        samples = [cpu[hashlib.sha256(x).digest()] for x in states[t][0]]
        stack = {w: (inputs[w][0], np.stack([v[w][1] for v in samples]),
                     np.stack([v[w][2] for v in samples])) for w in inputs}
        forecast = stack.pop("Breakout")
        path = folder/f"test_{t}.npz"
        with np.load(path) as f:
            V.check_candidates(f, stack, f"test_{t}")
        data = json.loads(path.with_suffix(".json").read_text())
        i = SAVES.index(t)
        key = {w: selector[w+"_route"][i] for w in S.WORLDS}
        row = W.reading(path, data, key, decoded, truth)
        result = extra(folder, t, selector["Breakout_route"][i], targets, court, copied, forecast)
        row.update(extra=result, d_age=A.ages(data["Key"]))
        return str(t), row

    unique = {hashlib.sha256(v).digest(): v for t in SAVES for v in states[t][0]}
    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        cpu = dict(zip(unique, pool.map(predict, unique.values()), strict=True))
        first = read(0)
        return dict((first, *pool.map(read, SAVES[1:])))


def rate(row, kind):
    entry = row[kind]
    return 100*entry["hits"]/entry["n"]


def decisions(rows):
    require(set(rows) == set(map(str, SAVES)), "Missing checkpoint")
    first = rows["0"]
    failed, lost, gains = [], [], []
    for t in SAVES:
        r = rows[str(t)]
        key = r["auto"]
        court = r["extra"]["Key"]
        require(r["extra"]["Copy"] == first["extra"]["Copy"], "Changed copy control")
        r["ball"] = rate(court, "ball")
        r["paddle"] = rate(court, "paddle")
        r["ball_gain"] = r["ball"]-rate(first["extra"]["Key"], "ball")
        r["copy_gain"] = r["ball"]-rate(r["extra"]["Copy"], "ball")
        r["d_drop"] = first["auto"]["D"]-key["D"]
        r["forced_drop"] = first["forced"][1]["D"]-r["forced"][1]["D"]
        r["drop"] = {k: first["auto"][k]-key[k] for k in ("A", "Discs", "poison")}
        keep = dict(joint=key["joint"] >= 60, D=key["D"] >= 80, food=key["Discs"] >= 45,
                    visual_D=r["d_drop"] <= 2, forced_D=r["forced_drop"] <= 2)
        learn = dict(ball=r["ball_gain"] >= 2, copy=r["copy_gain"] >= 2)
        r["retained"], r["learned"] = all(keep.values()), all(learn.values())
        r["failed"] = [k for k, ok in {**keep, **learn}.items() if not ok]
        r["passed"] = not r["failed"]
        if t >= 24000:
            if not r["retained"]:
                lost.append(t)
            if not r["learned"]:
                gains.append(t)
            if not r["passed"]:
                failed.append(t)
    worst = {}
    for k in ("A", "Discs", "poison"):
        t = max(SAVES, key=lambda i: rows[str(i)]["drop"][k])
        worst[k] = dict(tick=t, points=rows[str(t)]["drop"][k])
    return dict(rows=rows, failed=failed, retention_failed=lost, learning_failed=gains, worst_drop=worst,
                retained=not lost, learned=not gains, advance=not failed)


def summarize(rows, flags, selected, written, states, previous):
    for t in SAVES:
        r = rows[str(t)]
        r.update(A.changes(states[t], states[0]))
        r["proposals"] = np.bincount(selected[:t], minlength=3).tolist()
        r["writes"] = np.bincount(written[:t], minlength=4)[:3].tolist()
        r["skipped"] = t-sum(r["writes"])
    last = rows[str(N)]
    skipped = written == A.C.SKIP
    return dict(**decisions(rows), proposals=last["proposals"], writes=last["writes"],
                skipped=last["skipped"], unfamiliar=int(flags.sum()), longest_unfamiliar=C.longest(flags),
                pauses=int(np.sum(skipped & ~np.r_[False, skipped[:-1]])), longest_pause=C.longest(skipped),
                longest_proposals=[C.longest(selected == j) for j in range(3)],
                changes=int(np.count_nonzero(selected != np.r_[previous, selected[:-1]])))


def audit(out, start, cal, parent, vision, discs, workers, replay):
    require(workers > 0, "Expected positive worker count")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Wrong calibration")
    folder = out/"Steady"
    checkpoint = start/"Steady"/"240000.npz"
    saved = E.archived(checkpoint, C.STATE)
    np.testing.assert_array_equal(saved["indices"], ids, strict=True)
    initial = (saved["values"], saved["moments"], saved["steps"])
    old = E.archived(start/"Steady"/"selection.npz", C.SELECTION)
    C.opening(folder, start)
    frames = recording(out, start)
    history, targets = open_cases()
    print("Verified vm317 opening, seam, 48k court frames, successes and all open histories", flush=True)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    selector, flags = route(out, parent, old, model, frames, bounds["thresholds"]["Maximum"], history)
    chosen = selector["chosen"]
    written = A.masks(old["chosen"], chosen)["Steady"]
    losses, device = training(folder, frames, written, source, A.digest(checkpoint))
    states = A.checkpoints(folder, written, ids, initial, C.SNAPSHOTS)
    print("Verified writer proposals, pause, initial optimizer state, clocks and idle slots", flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
        A.replay(codec, net, base, ids, initial, frames[:1031].copy(), written, losses, states)
        print("Independent AdamW replay matched at ticks 500 and 1000", flush=True)
    rows = readings(folder, model, base, ids, states, selector, history, targets, workers)
    result = summarize(rows, flags, chosen, written, states, old["chosen"][-1])
    result.update(device=device, resume_sha256=A.digest(checkpoint))
    archive(out/"summary.json", result, False)
    print("Writes, late failures, retention and ball gains", result["writes"], result["failed"],
          result["retained"], result["learned"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "start", "cal", "parent", "vision", "discs"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--replay", action="store_true")
    audit(**vars(parser.parse_args()))
