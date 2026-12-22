"""Task 00333. Independently reconstruct the fourth rule, all writes and joint scores."""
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
import cross_check as X
import cross_discs
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import selective_check as C
import shift_check as G
import spread_check as S
import unbroken_check as U
import vectors_check as V
import writer_check as W


SAVES = (0, 500, 3000, 6000, 12000, 24000, 28000, 32000, 36000, 40000, 44000, 48000)
SNAPSHOTS = tuple(sorted((*SAVES, 1000)))
N = SAVES[-1]
# vm317 array contents in sorted field order. Hash payloads independently of compression.
STATE = "01146dca0469dec80e22a598cefef478572abaf30878421aa1166ba6724225d9"
SELECTION = "39e88abf32cf6d1e2be3af19fed72387a73f5ff6396f080d77c098403dd6b83b"
OPENING = "244560856140c4f5ccd78d775abf5b99a39dae9ff1c47f6b2b71b9086856413d"
PREVIOUS = "17f3089be40ea1ba26ab82e4740fd9ac291a756951c7a52603868bc5c3b94e74"


def substitution():
    rng = np.random.default_rng(333)
    while True:
        order = rng.permutation(16)
        successor = np.empty(16, np.uint8)
        successor[order] = np.roll(order, -1)
        if (successor != X.NEXT).all():
            return successor


def orbit(first, successor):
    pages = [first]
    for _ in range(15):
        pages.append(successor[pages[-1]])
    np.testing.assert_array_equal(successor[pages[-1]], first)
    return np.stack(pages)


def questions(successor):
    # Walk backward from each shared board by reversing the permutation.
    current = G.grids()
    inverse = np.argsort(successor)
    pages = [current]
    for _ in range(4):
        pages.insert(0, inverse[pages[0]].astype(np.uint8))
    held = np.repeat(np.stack(pages, axis=1), 7, axis=1)
    history = np.stack([held[:, 5+i:29+i] for i in range(7)])
    target = np.broadcast_to(successor[current], (7, 128, 16))
    require((history[:, :, -1] == current).all() and (target != X.NEXT[current]).all()
            and not np.any(np.all(history == target[:, :, None], axis=-1)), "Wrong E alignment")
    return history.reshape(896, 24, 16), G.IDS[target].reshape(896, 16)


def recording(out, start, successor):
    old = np.load(start/"frames.npy", mmap_mode="r")
    require(hashlib.sha256(old).hexdigest() == PREVIOUS, "Wrong previous recording")
    movie = np.load(out/"frames.npy", mmap_mode="r")
    require(movie.shape == (N+31, 64, 64) and movie.dtype == np.uint8, "Wrong E recording")
    np.testing.assert_array_equal(movie[:31], old[-31:], strict=True)
    seen = E.known()
    for seed, count in ((321, 16), (324, 16), (332, 80)):
        for i in range(count):
            x = np.random.default_rng([seed, i, 0]).permutation(16).astype(np.uint8)
            seen.add(X.identity(x))
    for w, lo, hi in E.FRESH:
        if w != "Discs":
            seen.update(X.identity(S.grid(w, i)) for i in range(lo, hi))
    for seed, count in ((303, 64), (320, 224)):
        rng = np.random.default_rng(seed)
        seen.update(X.identity(rng.permutation(16).astype(np.uint8)) for _ in range(count))
    held = {bytes(b) for b in orbit(G.grids(), successor).reshape(-1, 16)}
    require(len(held) == 128*16, "Repeated open E board")
    boards, phase = np.empty((96, 16), np.uint8), np.empty(96, np.uint8)
    for i in range(96):
        boards[i] = np.random.default_rng([333, i, 0]).permutation(16)
        phase[i] = np.random.default_rng([333, i, 1]).integers(7)
        pages = orbit(boards[i], successor)
        for b in pages:
            key = X.identity(b)
            require(key not in seen and bytes(b) not in held, "Repeated E board")
            seen.add(key)
        view = np.repeat(np.tile(G.pixels(pages), (5, 1, 1)), 7, axis=0)
        a, first = 31+500*i, int(phase[i])
        np.testing.assert_array_equal(movie[a:a+500], view[first:first+500], strict=True)
    with np.load(out/"stream.npz") as f:
        require(set(f) == {"boards", "phase"}, "Wrong stream metadata")
        np.testing.assert_array_equal(boards, f["boards"], strict=True)
        np.testing.assert_array_equal(phase, f["phase"], strict=True)
    return movie


@torch.inference_mode()
def selection(out, parent, model, frames, old, threshold, histories):
    clips = np.load(out/"clips.npy", mmap_mode="r")
    loss = np.load(out/"loss.npy")
    require(clips.shape == (N+28, 64, 4, 4) and clips.dtype == np.float32
            and np.isfinite(clips).all(), "Invalid clips")
    require(loss.shape == (N, 2) and loss.dtype == np.float32 and np.isfinite(loss).all()
            and (loss >= 0).all(), "Invalid probe errors")
    for j in np.unique(np.array(SNAPSHOTS)//384*384):
        idx = np.arange(j, min(j+384, len(clips)))[:, None]+np.arange(4)
        codes = model.codes(torch.from_numpy(frames[idx]))[:, 0].numpy()
        np.testing.assert_array_equal(codes, clips[j:j+len(codes)], strict=True)
    for j in np.unique(np.minimum(SNAPSHOTS, N-1)//64*64):
        U.probe_batch(model, frames[j:j+95], clips[j:j+92], loss[j:j+64], np.empty((64, 4096)), 0)
    flags = loss.sum(1) > threshold
    record = A.continue_router(A.features(clips, N), flags, old, old["high"][-1], SAVES)
    cases = E.archived(parent/"keys.npz", E.KEYS)
    cases["E"] = np.concatenate([S.lag(model.codes(torch.from_numpy(G.pixels(h))).numpy())
                                  for h in np.split(histories, 14)])
    for w in (*S.WORLDS, "E"):
        route = S.classify(cases[w], record["sums"])
        if w != "E":
            np.testing.assert_array_equal(route[0], old[w+"_route"][-1], strict=True)
        record[w+"_route"] = route
    for path in (out/"routing.npz", out/"Steady"/"selection.npz"):
        with np.load(path) as f:
            require(set(f) == set(record), "Wrong route fields")
            for k, x in record.items():
                if k == "sums":
                    np.testing.assert_allclose(f[k], x, strict=True, rtol=1e-10, atol=1e-10)
                else:
                    np.testing.assert_array_equal(f[k], x, strict=True, err_msg=k)
    return record, flags


def trace(folder, source, resume, frames, written):
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm="Steady", source=source, resume_sha256=resume, seed=333, saves=list(SAVES),
                    private=15808, shared=2683392, lr=A.LR)
    require(set(info) == set(expected) | {"device", "cuda", "torch"}
            and all(info[k] == v for k, v in expected.items()), "Wrong trial settings")
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Wrong training fields")
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(hashlib.sha256(frames).digest(), np.uint8),
                                      strict=True)
        np.testing.assert_array_equal(f["chosen"], written, strict=True)
        costs = f["losses"]
    C.validate_costs(costs, written)
    return costs, info["device"]


def answers(dguess, eguess, dtruth, etruth, dids, eids):
    require(dtruth.shape == etruth.shape and (dtruth != etruth).all(), "Not all D/E positions conflict")
    orders = np.arange(len(dtruth))
    d = dguess[dids, orders]
    e = eguess[eids, orders]
    hit_d, hit_e = d == dtruth, e == etruth
    counts = dict(D=int(hit_d.sum()), E=int(hit_e.sum()), both=int((hit_d & hit_e).sum()),
                  replacement=int((d == etruth).sum()), choice=np.bincount(eids, minlength=3).tolist())
    return counts, hit_e


def extra(folder, t, key, decoded, truth, etruth, data):
    path = folder/f"extra_{t}.npz"
    rows = json.loads(path.with_suffix(".json").read_text())
    require(set(rows) == {"Key", "Auto", "First", "Second", "Third"}, "Wrong E readouts")
    with np.load(folder/f"test_{t}.npz") as old, np.load(path) as f:
        require(set(f) == {"E_loss", "E_choice", "E_pixels", "E_sample"}, "Wrong E forecast fields")
        loss, images, sample = f["E_loss"], f["E_pixels"], f["E_sample"]
        require(loss.shape == (3, 896, 2) and loss.dtype == np.float32 and (loss >= 0).all()
                and np.isfinite(loss).all(), "Wrong E prefix evidence")
        require(images.shape == (3, 896, 64, 64) and images.dtype == np.uint8
                and sample.shape == (3, 2, 8, 64, 64) and sample.dtype == np.uint8, "Wrong E images")
        np.testing.assert_array_equal(sample[:, :, 6], images[:, [0, 384]], strict=True)
        choice = loss.sum(-1).argmin(0).astype(np.uint8)
        np.testing.assert_array_equal(f["E_choice"], choice, strict=True)
        dguess = np.stack([W.decode("D", x, decoded)[0] for x in old["D_pixels"]])
        eguess = np.stack([W.decode("E", x, decoded)[0] for x in images])
        readers = dict(Key=(key["D"], key["E"]), Auto=(old["D_choice"], choice))
    for j, name in enumerate(("First", "Second", "Third")):
        fixed = np.full(896, j, np.uint8)
        readers[name] = fixed, fixed
    for name, (dids, eids) in readers.items():
        expected, hit = answers(dguess, eguess, truth["D"][0].reshape(896, 16), etruth, dids, eids)
        require(rows[name] == expected and expected["D"] == data[name]["D"]["correct"],
                f"Wrong D/E counts at {t} using {name}")
        if name == "Key":
            ages = hit.reshape(7, -1).sum(1).tolist()
    return rows, ages


def opening(folder, start):
    # At tick zero neither retrieval nor the three neural functions can have changed.
    reference = E.archived(start/"Steady"/"test_240000.npz", OPENING)
    with np.load(folder/"test_0.npz") as f:
        require(set(f) == set(reference), "Changed opening fields")
        for k, x in reference.items():
            np.testing.assert_array_equal(f[k], x, strict=True, err_msg=k)


@torch.inference_mode()
def probes(model, histories):
    boards = np.array([0, 17, 32, 49, 64, 81, 96, 113])
    ids = (128*np.arange(7)[:, None]+boards).ravel()
    cases = {"E": (ids, G.pixels(histories[ids]))}
    for w in ("D", "A"):
        seen = X.letters(w)[0].reshape(896, 24, 16)
        cases[w] = ids, G.pixels(seen[ids])
    motion = (256*np.arange(4)[:, None]+np.arange(0, 256, 17)).ravel()
    cases["Discs"] = motion, cross_discs.cases()[0][motion]
    inputs = {}
    for w, (ii, frames) in cases.items():
        x = torch.from_numpy(frames)
        inputs[w] = (ii, model.codes(x[:, :16]), model.codes(x[:, 16:]),
                     x[:, 16:].double()/255, model.codes(x))
    return inputs


def readings(folder, model, base, ids, states, selector, histories, etruth, workers):
    opening_inputs = probes(model, histories)
    truth, decoded = W.targets(), {}
    local = threading.local()

    def fingerprint(values):
        return hashlib.sha256(values).digest()

    # Clone parameters with normal version counters before predictor inference.
    @torch.no_grad()
    def predict(values):
        if not hasattr(local, "model"):
            local.model = copy.deepcopy(model)
        weights = base["weights"].index_copy(0, torch.from_numpy(ids), torch.from_numpy(values))
        return V.predict_cpu(local.model, opening_inputs, weights)

    def independent(t):
        predicted = [cpu[fingerprint(x)] for x in states[t][0]]
        for name, worlds in (("test", S.WORLDS), ("extra", ("E",))):
            stack = {w: (opening_inputs[w][0], np.stack([v[w][1] for v in predicted]),
                         np.stack([v[w][2] for v in predicted])) for w in worlds}
            with np.load(folder/f"{name}_{t}.npz") as f:
                V.check_candidates(f, stack, f"{name}_{t}")
        path = folder/f"test_{t}.npz"
        data = json.loads(path.with_suffix(".json").read_text())
        key = {w: selector[w+"_route"][SAVES.index(t)] for w in S.WORLDS}
        row = W.reading(path, data, key, decoded, truth)
        key["E"] = selector["E_route"][SAVES.index(t)]
        other, ages = extra(folder, t, key, decoded, truth, etruth, data)
        row.update(extra=other, d_age=A.ages(data["Key"]), e_age=ages)
        return str(t), row

    unique = {fingerprint(v): v for t in SAVES for v in states[t][0]}
    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        cpu = dict(zip(unique, pool.map(predict, unique.values()), strict=True))
        # Warm the cache for unchanged slots once before sharing their decoded images.
        first = independent(0)
        return dict((first, *pool.map(independent, SAVES[1:])))


def longest(mask):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int((boundaries[1::2]-boundaries[::2]).max(initial=0))


def decisions(rows):
    require(set(rows) == set(map(str, SAVES)), "Missing checkpoint")
    opening_d, opening_forced = rows["0"]["auto"]["D"], rows["0"]["forced"][1]["D"]
    failed = []
    for t in SAVES:
        r = rows[str(t)]
        key, extra_key = r["auto"], r["extra"]["Key"]
        r["E"] = 100*extra_key["E"]/14336
        r["DE"] = 100*extra_key["both"]/14336
        r["replacement"] = 100*extra_key["replacement"]/14336
        r["d_drop"] = opening_d-key["D"]
        r["forced_drop"] = opening_forced-r["forced"][1]["D"]
        tests = dict(joint=key["joint"] >= 60, D=key["D"] >= 80, food=key["Discs"] >= 45,
                     E=r["E"] >= 80, DE=r["DE"] >= 60,
                     retained=r["d_drop"] <= 2, forced=r["forced_drop"] <= 2)
        r["failed"] = [k for k, passed in tests.items() if not passed]
        r["passed"] = not r["failed"]
        if t >= 24000 and not r["passed"]:
            failed.append(t)
    return dict(rows=rows, failed=failed, advance=not failed)


def summarize(rows, flags, selected, written, states, previous):
    for t in SAVES:
        r = rows[str(t)]
        r.update(A.changes(states[t], states[0]))
        r["proposals"] = np.bincount(selected[:t], minlength=3).tolist()
        r["writes"] = np.bincount(written[:t], minlength=4)[:3].tolist()
        r["skipped"] = t-sum(r["writes"])
    last = rows[str(N)]
    skipped = written == C.SKIP
    return dict(**decisions(rows), proposals=last["proposals"], writes=last["writes"],
                skipped=last["skipped"], unfamiliar=int(flags.sum()), longest_unfamiliar=longest(flags),
                pauses=int(np.sum(skipped & ~np.r_[False, skipped[:-1]])), longest_pause=longest(skipped),
                longest_proposals=[longest(selected == j) for j in range(3)],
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
    saved = E.archived(checkpoint, STATE)
    np.testing.assert_array_equal(saved["indices"], ids, strict=True)
    initial = (saved["values"], saved["moments"], saved["steps"])
    old = E.archived(start/"Steady"/"selection.npz", SELECTION)
    opening(folder, start)
    successor = substitution()
    histories, etruth = questions(successor)
    frames = recording(out, start, successor)
    print("Verified vm317 opening, 31 carried frames, E cycle and board separation", flush=True)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    selector, flags = selection(out, parent, model, frames, old, bounds["thresholds"]["Maximum"], histories)
    chosen = selector["chosen"]
    written = A.masks(old["chosen"], chosen)["Steady"]
    losses, device = trace(folder, source, A.digest(checkpoint), frames, written)
    states = A.checkpoints(folder, written, ids, initial, SNAPSHOTS)
    print("Verified writer proposals, pause, initial optimizer state, clocks and idle slots", flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
        A.replay(codec, net, base, ids, initial, frames[:1031].copy(), written, losses, states)
        print("Independent AdamW replay matched at ticks 500 and 1000", flush=True)
    rows = readings(folder, model, base, ids, states, selector, histories, etruth, workers)
    result = summarize(rows, flags, chosen, written, states, old["chosen"][-1])
    result.update(device=device, successor=successor.tolist(), resume_sha256=A.digest(checkpoint))
    archive(out/"summary.json", result, False)
    print("Writes, late failures and simultaneous learning", result["writes"], result["failed"],
          result["advance"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "start", "cal", "parent", "vision", "discs"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--replay", action="store_true")
    audit(**vars(p.parse_args()))
