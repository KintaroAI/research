"""Task 00342. Audit the state transfer and the first four-world return stream."""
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
import competition_check as C
import cross_check as X
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import shift_check as G
import spread_check as S
import synapse_check as Y
import unbroken_check as U
import vectors_check as V
import veto_check as Q
import writer_check as W

ARMS = ("Three", "Four")
WORLDS = ("A", "Discs", "D", "E")
SAVES = tuple(sorted((*C.SAVES, 1000, 2000)))
PROBES = "45bd8c49807ad96a81b561529bf76ceea5f5bb12b3fb534b1087c2b905d5faa4"
SELECT = {"Three": "460e71088b14c38c014c19597ce1ee98414db37cc6604a3cf0b28a32be0d3d61",
          "Four": "90553f432892203958dc1196d8030b318fb3427c1e99b625e6f4a768fafc596d"}
FOUR_STATE = "3b969be381160ec9a7079dd1d620d0c122de9edeb81bf4af8b8839d9e2c57982"


def ratios(writer, own, peer):
    ratios_ = []
    for j in (0, 2):
        rows = writer == j
        x, y = own[rows, 1], peer[rows, 1]
        require(len(x) and (x >= 0).all() and (y >= 0).all() and x.sum() > 0, "Missing pixel samples")
        ratios_.append(float(y.sum(dtype=np.float64)/x.sum(dtype=np.float64)))
    return ratios_


def policy(out, three):
    probes = E.archived(three/"calibration.npz", PROBES)
    ratio = ratios(probes["writer"], probes["self_loss"], probes["peer_loss"])
    retire = (0, 2)[int(np.argmin(ratio))]
    matches = []
    for arm in ("Lower", "Higher"):
        with np.load(three/arm/"selection.npz") as f:
            if int(f["retire"]) == retire:
                matches.append(arm)
    require(len(matches) == 1, "Pixel policy must choose one source")
    actual = json.loads((out/"policy.json").read_text())
    require(set(actual) == {"source_arm", "ratio"} and actual["source_arm"] == matches[0],
            "Unexpected source policy")
    np.testing.assert_allclose(actual["ratio"], ratio, atol=1e-12, rtol=1e-12)
    return dict(source_arm=matches[0], ratio=ratio)


def resume(folders, ids):
    """The three surviving openings also occur verbatim in the four-slot control."""
    ref = E.archived(folders["Four"]/"48000.npz", FOUR_STATE)
    np.testing.assert_array_equal(ref["indices"], ids, strict=True)
    state = tuple(ref[k] for k in ("values", "moments", "steps"))
    old = {a: E.archived(folder/"selection.npz", SELECT[a]) for a, folder in folders.items()}
    three = old["Three"]
    retired, survivor = int(three["retire"]), int(three["survivor"])
    require({retired, survivor} == {0, 2}, "Expected one recycled familiar writer")
    layout = np.arange(3)
    layout[retired] = 3
    with np.load(folders["Three"]/"48000.npz") as f:
        require(set(f) == set(ref), "Wrong recycled opening fields")
        np.testing.assert_array_equal(f["indices"], ids, strict=True)
        for k in ("values", "moments", "steps"):
            np.testing.assert_array_equal(f[k], ref[k][layout], strict=True)
    for k in ("sums", "counts", "high"):
        v = old["Four"][k][-1]
        expected = v[layout].copy()
        expected[survivor] += v[retired]
        np.testing.assert_array_equal(three[k][-1], expected, strict=True)
    np.testing.assert_array_equal(three["chosen"][-31:], np.full(31, retired, np.uint8), strict=True)
    np.testing.assert_array_equal(old["Four"]["chosen"][-31:], np.full(31, 3, np.uint8), strict=True)
    return {"Three": tuple(v[layout] for v in state), "Four": state}, old


def recording(out, letter):
    prior = Q.arrays(letter, {"frames": Y.MOVIE})["frames"]
    movie = np.load(out/"frames.npy", mmap_mode="r")
    require(movie.shape == (48031, 64, 64) and movie.dtype == np.uint8, "Wrong recording dimensions")
    np.testing.assert_array_equal(movie[:31], prior[-31:], strict=True)
    motion = E.motion(np.zeros(24, int), n=500, seed=342).reshape(12, 1000, 64, 64)
    labels = np.tile(np.repeat(np.arange(4, dtype=np.uint8), 1000), 12)
    boards, phase = np.empty((36, 16), np.uint8), np.empty(36, np.uint8)
    successor = C.substitution()
    seen = E.known()
    for seed, n in ((321, 16), (324, 16), (332, 80), (333, 96)):
        for i in range(n):
            first = np.random.default_rng([seed, i, 0]).permutation(16).astype(np.uint8)
            for b in (C.orbit(first, successor) if seed == 333 else [first]):
                seen.add(X.identity(b))
    held = {bytes(b) for b in C.orbit(G.grids(), successor).reshape(-1, 16)}
    j = 0
    for i, world in enumerate(WORLDS*12):
        if world == "Discs":
            expected = motion[i//4]
        else:
            board = boards[j] = np.random.default_rng([342, j, 0]).permutation(16).astype(np.uint8)
            phase[j] = np.random.default_rng([342, j, 1]).integers(7)
            pages = C.orbit(board, successor) if world == "E" else X.pages(world, board)
            identities = {X.identity(b) for b in pages}
            require(seen.isdisjoint(identities) and held.isdisjoint(map(bytes, pages)),
                    "Repeated training or open board")
            seen.update(identities)
            expected = G.pixels(pages)[((np.arange(1000)+phase[j])//7) % 16]
            j += 1
        a = 31+1000*i
        np.testing.assert_array_equal(movie[a:a+1000], expected, strict=True)
    with np.load(out/"stream.npz") as f:
        require(set(f) == {"labels", "phase", "boards"}, "Wrong stream fields")
        for k, x in dict(labels=labels, phase=phase, boards=boards).items():
            np.testing.assert_array_equal(f[k], x, strict=True)
    return movie, labels


@torch.inference_mode()
def observations(out, movie, model, weights, workers):
    torch.nn.utils.vector_to_parameters(weights.clone(), model.predictor.parameters())
    clips, loss = (np.load(out/f"{k}.npy", mmap_mode="r") for k in ("clips", "loss"))
    require(clips.shape == (48028, 64, 4, 4) and loss.shape == (48000, 2)
            and clips.dtype == loss.dtype == np.float32 and np.isfinite(clips).all()
            and np.isfinite(loss).all() and (loss >= 0).all(), "Bad clip or reference arrays")
    # Re-run the original batches around every change, including both ends.
    @torch.inference_mode()
    def clip(j):
        idx = np.arange(j, min(j+384, len(clips)))[:, None]+np.arange(4)
        codes = model.codes(torch.from_numpy(movie[idx]))[:, 0].numpy()
        np.testing.assert_array_equal(codes, clips[j:j+len(codes)], strict=True)

    @torch.inference_mode()
    def probe(j):
        U.probe_batch(model, movie[j:j+95], clips[j:j+92], loss[j:j+64], np.empty((64, 4096)), 0)

    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        list(pool.map(clip, np.arange(0, 48001, 1000)//384*384))
        list(pool.map(probe, np.r_[np.arange(0, 48000, 1000)//64*64, 48000-64]))
    return clips, loss


def route(keys, flags, old, ticks):
    previous = int(old["chosen"][-1])
    sums, counts, high = (old[k][-1].copy() for k in ("sums", "counts", "high"))
    require((counts > 0).all() and ticks[0] == 0 and ticks[-1] == len(flags), "Invalid full bank")
    snapshots = [(sums.copy(), counts.copy(), high.copy())]
    chosen = np.full(len(flags), Q.REFUSE, np.uint8)
    score, threshold = np.empty((2, len(flags)), np.float64)
    for i, (x, f) in enumerate(zip(keys, flags, strict=True)):
        j, score[i], threshold[i] = B.admit(x, f, sums, counts, high, previous, True, .05)
        previous = chosen[i] = j
        if j != Q.REFUSE:
            sums[j] += x
            counts[j] += 1
            high[j] += f
        if i+1 in ticks:
            snapshots.append((sums.copy(), counts.copy(), high.copy()))
    sums, counts, high = map(np.stack, zip(*snapshots, strict=True))
    return dict(chosen=chosen, similarity=score, threshold=threshold, ticks=np.asarray(ticks, np.int64),
                sums=sums, counts=counts, high=high, held=np.zeros(len(flags), bool),
                requests=np.zeros(len(flags), bool))


def trace(folder, arm, previous, source, ticks, frames, writes, n):
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm=arm, source=source, source_arm=previous.name, seed=342, saves=list(ticks),
                    resume_sha256=A.digest(previous/"48000.npz"), private=15808, shared=2683392, lr=A.LR)
    require(set(info) == set(expected) | {"device", "torch", "cuda"}
            and all(info[k] == v for k, v in expected.items()), "Wrong continuation settings")
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Wrong training fields")
        raw = hashlib.sha256(frames[:len(writes)+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(raw, np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], writes, strict=True)
        costs = f["losses"]
    require(costs.shape == (len(writes), 2) and costs.dtype == np.float32 and np.isfinite(costs).all()
            and (costs[writes == n] == -1).all() and (costs[writes < n] >= 0).all(), "Bad write trace")
    return costs, info["device"]


def equivalent(states, writes, costs):
    """The same high-error writers receive identical windows in the two banks."""
    for j, k in ((1, 1), (0, 3)):
        a, b = writes["Three"] == j, writes["Four"] == k
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(costs["Three"][a], costs["Four"][b], strict=True)
        for t in states["Three"]:
            for left, right in zip(states["Three"][t], states["Four"][t], strict=True):
                np.testing.assert_array_equal(left[j], right[k], strict=True)


def predictions(out, folders, model, base, ids, states, ticks, histories, workers):
    inputs = C.probes(model, histories)
    opening = {}
    for arm, branch in states.items():
        for v in branch[0][0]:
            name = Q.fingerprint(v)
            opening.setdefault(name, []).append(folders[arm].parent/"forecasts"/f"{name}.npz")
    private = {Q.fingerprint(v): v for branch in states.values() for t in ticks for v in branch[t][0]}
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
        for archive_path in opening.get(token, ()):
            with np.load(archive_path) as previous:
                require(set(saved) == set(previous), "Wrong opening forecast layout")
                for k, arr in saved.items():
                    np.testing.assert_array_equal(arr, previous[k], strict=True, err_msg=k)
        return Y.decode(saved, cpu, token[:12])

    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        return dict(zip(private, pool.map(check, private), strict=True))


def coverage(labels, chosen, writes, n):
    """Classify training windows including the last 31 E frames before this recording."""
    windows = np.lib.stride_tricks.sliding_window_view(np.r_[np.full(31, 3, np.uint8), labels], 32)
    pure = (windows == windows[:, -1:]).all(1)
    require(len(labels) == len(chosen) == len(writes) and (writes <= n).all()
            and np.all((chosen < n) | (chosen == Q.REFUSE))
            and np.all(chosen[writes < n] == writes[writes < n]), "Invalid coverage")
    result = {}
    for i, world in enumerate((*WORLDS, "mixed")):
        rows = pure & (labels == i) if i < 4 else ~pure
        proposed = np.bincount(chosen[rows], minlength=n)[:n]
        updated = np.bincount(writes[rows], minlength=n+1)[:n]
        total, accepted, count = int(rows.sum()), int(proposed.sum()), int(updated.sum())
        result[world] = dict(total=total, accepted=accepted, refused=total-accepted, updates=count,
                             paused=accepted-count, proposals=proposed.tolist(), writes=updated.tolist())
    return result


def summarize(rows, states, record, written, labels, ticks):
    chosen = record["chosen"]
    n = len(states[0][2])
    for t in ticks:
        r = rows[str(t)]
        r.update(A.changes(states[t], states[0]))
        r["proposals"] = np.bincount(chosen[:t], minlength=n)[:n].tolist()
        r["writes"] = np.bincount(written[:t], minlength=n+1)[:n].tolist()
        r["refusals"] = int((chosen[:t] == Q.REFUSE).sum())
        r["skipped"] = t-sum(r["writes"])
        r["paused"] = r["skipped"]-r["refusals"]
        pct = r["Key"]["pct"]
        r["drop"] = {k: rows["0"]["Key"]["pct"][k]-v for k, v in pct.items()}
        r["over_two"] = [k for k, value in r["drop"].items() if value > 2]
        r["failed"] = Y.floors(pct)
        r["passed"] = not r["failed"]
    late = [t for t in ticks if t >= 24000]
    failed = [t for t in late if not rows[str(t)]["passed"]]
    worst = {}
    for k in rows["0"]["drop"]:
        t = max(ticks, key=lambda i: rows[str(i)]["drop"][k])
        worst[k] = dict(tick=t, points=rows[str(t)]["drop"][k])
    six = rows["6000"]["Key"]["pct"]
    last = rows[str(ticks[-1])]
    result = {k: last[k] for k in ("proposals", "writes", "refusals", "paused", "skipped")}
    result.update(rows=rows, failed=failed, sustained=len(late) == 7 and not failed,
                  collapsed=min(six["D"], six["E"]) < 20, worst_drop=worst,
                  coverage=coverage(labels[:len(chosen)], chosen, written, n))
    return result


def decision(results, end):
    proceed = not all(results[a]["collapsed"] for a in ARMS)
    require(end == 6000 or (end == 48000 and proceed), "Continued despite the early stop")
    return dict(arms=results, end=end, proceed=proceed, advance=any(results[a]["sustained"] for a in ARMS))


def audit(out, vision, discs, letter, parent, cal, four, three, workers, replay, arms):
    require(workers > 0 and sorted(arms) == sorted(ARMS), "Expected both capacity controls")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with np.load(out/arms[0]/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, 48000), "Invalid horizon")
    ticks = tuple(t for t in SAVES if t <= end)
    choice = policy(out, three)
    folders = dict(Three=three/choice["source_arm"], Four=four/"Spare")
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    initial, old = resume(folders, ids)
    movie, labels = recording(out, letter)
    clips, loss = observations(out, movie, model, base["weights"], workers)
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Wrong reference calibration")
    flags = loss[:end].sum(1) > bounds["thresholds"]["Maximum"]
    cases, histories, etruth = B.questions(parent, model)
    for folder in (three, four, out):
        np.testing.assert_allclose(np.load(folder/"letter_keys.npy"), cases["E"], atol=1e-10,
                                   rtol=1e-10, strict=True)
    print("Verified both handoffs, pixel policy, four-world recording and sampled inputs", choice, flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
    states, records, writes, devices, losses = {}, {}, {}, {}, {}
    for arm in arms:
        n = len(initial[arm][2])
        folder = out/arm
        keys = A.features(clips[:end+28], end)
        rec = records[arm] = route(keys, flags, old[arm], ticks)
        B.selection(folder, cases, rec)
        for w in Y.WORLDS:
            np.testing.assert_array_equal(rec[w+"_route"][0], old[arm][w+"_route"][-1], strict=True)
        writes[arm] = Q.writes(old[arm]["chosen"], rec["chosen"], n)
        costs, devices[arm] = trace(folder, arm, folders[arm], source, ticks, movie, writes[arm], n)
        losses[arm] = costs
        states[arm] = Q.checkpoints(folder, ids, initial[arm], writes[arm], ticks)
        print(arm, "Verified admission, paused and applied examples, state and clocks", flush=True)
        if replay:
            Q.replay_first(codec, net, base, ids, movie, writes[arm], costs, states[arm])
            print(arm, "Independent replay matched at 500 and 1000", flush=True)
    require(len(set(devices.values())) == 1, "Expected identical device type")
    equivalent(states, writes, losses)
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth["E"] = etruth
    decoded = predictions(out, folders, model, base, ids, states, ticks, histories, workers)
    results = {}
    for arm in arms:
        rows = B.readings(out/arm, ticks, states[arm], records[arm], decoded, truth)
        require(rows["0"] == json.loads((folders[arm]/"score_48000.json").read_text()),
                "Changed opening decisions")
        results[arm] = summarize(rows, states[arm], records[arm], writes[arm], labels, ticks)
        print(arm, "Late failures and coverage", results[arm]["failed"], results[arm]["coverage"], flush=True)
    result = decision(results, end)
    result.update(device=devices[arms[0]], policy=choice, unfamiliar=int(flags.sum()))
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "letter", "parent", "cal", "four", "three"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--arms", nargs="+", required=True, choices=ARMS)
    audit(**vars(p.parse_args()))
