"""Task 00332. Audit the continuation from Steady and the cold return of D."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import cross_check as X
import envelope_check as E
import familiarity_check as H
import folio_check as F
from folio_check import require
from folio_eval import archive
import ongoing_check as O
import packed_check as P
import second_stream_check as B
import selective_check as C
import shift_check as G
import spread_check as S
from steady_check import pauses
import transition_check as T
import unbroken_check as U
import vectors_check as V
import writer_check as W


ARMS = ("All", "Steady")
SAVES = (0, 500, 3000, 6000, 12000, 24000, 48000, 96000, 120000,
         144000, 168000, 192000, 216000, 240000)
SNAPSHOTS = tuple(sorted((*SAVES, 1000)))
N, LR = SAVES[-1], .00030
# Hash the underlying arrays in sorted key order from the two audited sources.
STATE = "c4d78ba64f48afdea64db16fae70b121f71193f1c055d768aa539c2201bc5a3c"
SELECTION = "59ca6296bddf610b97e540bd3147ca2e94456f16d544ae3fb9b575d9a9a761c2"
TRAINING = "db3a0dd65cf3d8980c3439225d181f319f8bc99fe6f3a2d08efbea559b0d5a79"
OLD_LOSS = "7c2eae2048e37f71b00d76adfb13692714a496d924461c0c11d5889c835ff93c"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resume(start, prior, limit, ids):
    folder = start/"Steady"
    old = E.archived(folder/"selection.npz", SELECTION)
    training = E.archived(folder/"training.npz", TRAINING)
    state = E.archived(folder/"48000.npz", STATE)
    routes = E.archived(prior/"routes.npz", O.ROUTES)
    loss = np.load(prior/"loss.npy")
    require(hashlib.sha256(loss).hexdigest() == OLD_LOSS, "Changed opening probe errors")
    proposals = routes["chosen"][0, 2]
    np.testing.assert_array_equal(old["chosen"], proposals, strict=True)
    np.testing.assert_array_equal(training["chosen"], np.where(pauses(proposals), C.SKIP, proposals),
                                  strict=True)
    np.testing.assert_array_equal(state["indices"], ids, strict=True)
    steps = 900480+np.bincount(training["chosen"], minlength=4)[:3]
    np.testing.assert_array_equal(state["steps"], steps, strict=True)
    np.testing.assert_array_equal(old["sums"][-1], routes["sums"][0, 2], strict=True)
    held = routes["held"][0, 2]
    counts = np.bincount(proposals[~held], minlength=3)
    np.testing.assert_array_equal(counts, old["counts"][-1], strict=True)
    hot = loss[6:-31].sum(axis=1) > limit
    high = np.bincount(proposals[hot & ~held], minlength=3)
    reported = json.loads((prior/"summary.json").read_text())["results"][0]["Provisional"]
    require(reported["high"] == high.tolist() and reported["counts"] == counts.tolist()
            and (counts > 0).all() and not held[-1], "Wrong committed router state")
    return (state["values"], state["moments"], steps), old, high


def recording(out, prior):
    previous = np.load(prior/"frames.npy", mmap_mode="r")
    require(hashlib.sha256(previous).hexdigest() == O.FRAMES, "Wrong preceding movie")
    before = E.archived(prior/"stream.npz", C.STREAM)
    require((before["labels"][-500:] == 1).all(), "Expected a motion tail")
    frames = np.load(out/"frames.npy", mmap_mode="r")
    require(frames.shape == (N+31, 64, 64) and frames.dtype == np.uint8, "Wrong recording format")
    np.testing.assert_array_equal(frames[:31], previous[-31:], strict=True)
    motion = E.motion(np.zeros(80, int), n=500, seed=332)
    boards = np.empty((80, 16), np.uint8)
    phase = np.empty(80, np.uint8)
    labels = np.full(N, 1, np.uint8)
    seen = E.known() | {X.identity(board) for board in before["boards"]}
    for i in range(80):
        a = 3000*i
        boards[i] = np.random.default_rng([332, i, 0]).permutation(16)
        phase[i] = np.random.default_rng([332, i, 1]).integers(7)
        orbit = X.identity(boards[i])
        require(orbit not in seen, "Repeated training or open board orbit")
        seen.add(orbit)
        # Explicitly rotate once per board, then repeat the sixteen-board cycle.
        pages = G.pixels(X.pages("A", boards[i]))
        expected = pages[((np.arange(2500)+phase[i])//7) % 16]
        np.testing.assert_array_equal(frames[a+31:a+2531], expected, strict=True)
        np.testing.assert_array_equal(frames[a+2531:a+3031], motion[i], strict=True)
        labels[a:a+2500] = 2
    with np.load(out/"stream.npz") as f:
        require(set(f) == {"boards", "phase", "labels"}, "Incorrect stream fields")
        for name, x in dict(boards=boards, phase=phase, labels=labels).items():
            np.testing.assert_array_equal(f[name], x, strict=True)
    return frames, labels


@torch.inference_mode()
def observations(out, model, frames):
    clips = np.load(out/"clips.npy", mmap_mode="r")
    loss = np.load(out/"loss.npy")
    require(clips.shape == (N+28, 64, 4, 4) and clips.dtype == np.float32
            and np.isfinite(clips).all(), "Wrong clip encoding")
    require(loss.shape == (N, 2) and loss.dtype == np.float32 and np.isfinite(loss).all()
            and (loss >= 0).all(), "Invalid probe error")
    # Cover the carried tail, motion transitions, every saved interval and
    # the final partial clip batch. No window can wrap after the last frame.
    points = np.unique(np.r_[SAVES, 2500, 2999, 122500, 237000, 239500, N-1])
    for a in np.unique(points//384*384):
        end = min(a+384, len(clips))
        x = frames[np.arange(a, end)[:, None]+np.arange(4)]
        np.testing.assert_array_equal(model.codes(torch.from_numpy(x))[:, 0].numpy(), clips[a:end],
                                      strict=True)
    for a in np.unique(np.minimum(points, N-1)//64*64):
        U.probe_batch(model, frames[a:a+95], clips[a:a+92], loss[a:a+64], np.empty((64, 4096)), 0)
    return clips, loss


def features(clips, n):
    """Use only the six input clips. Keep memory bounded across 240k keys."""
    require(len(clips) == n+28, "Incomplete history")
    for i in range(0, n, 128):
        k = np.arange(i, min(i+128, n))[:, None]
        z = clips[k+4*np.arange(6)]
        x = z.swapaxes(1, 2).reshape(len(k), 64, 6, 16).astype(np.float64)
        x -= x.mean(axis=(2, 3), keepdims=True)
        left = x[:, :, :-1].reshape(len(k), 64, 80)
        right = x[:, :, 1:].reshape(len(k), 64, 80)
        key = (left @ right.swapaxes(1, 2)).reshape(len(k), 4096)
        norm = np.linalg.norm(key, axis=1, keepdims=True)
        require(np.isfinite(norm).all() and (norm > 0).all(), "Invalid visual key")
        yield from key/norm


def continue_router(keys, flags, old, high, ticks=SAVES):
    total, counts = old["sums"][-1].copy(), old["counts"][-1].copy()
    unusual = high.copy()
    require((counts > 0).all() and len(flags) == ticks[-1], "Missing slot or proposal")
    previous = old["chosen"][-1]
    chosen = np.empty(len(flags), np.uint8)
    snapshots = [(total.copy(), counts.copy(), unusual.copy())]
    for t, (key, flag) in enumerate(zip(keys, flags, strict=True), 1):
        slot = H.choose(key, flag, total, counts, unusual, previous)
        chosen[t-1] = previous = slot
        total[slot] += key
        counts[slot] += 1
        unusual[slot] += flag
        if t in ticks:
            snapshots.append((total.copy(), counts.copy(), unusual.copy()))
    sums, counts, high = map(np.stack, zip(*snapshots, strict=True))
    return dict(chosen=chosen, sums=sums, counts=counts, high=high)


def selection(out, parent, clips, loss, threshold, old, high):
    active = loss.sum(1) > threshold
    record = continue_router(features(clips, len(active)), active, old, high)
    cases = E.archived(parent/"keys.npz", E.KEYS)
    for w in S.WORLDS:
        path = S.classify(cases[w], record["sums"])
        np.testing.assert_array_equal(path[0], old[w+"_route"][-1], strict=True)
        record[w+"_route"] = path
    for folder in (out, out/"All", out/"Steady"):
        path = folder/("routing.npz" if folder == out else "selection.npz")
        with np.load(path) as f:
            require(set(f) == set(record), "Wrong routing archive")
            for k, x in record.items():
                if k == "sums":
                    np.testing.assert_allclose(f[k], x, strict=True, rtol=1.e-10, atol=1.e-10)
                else:
                    np.testing.assert_array_equal(f[k], x, strict=True, err_msg=k)
    return record


def masks(previous, proposals):
    require(len(previous) >= 31, "Missing prior writer history")
    paused = pauses(np.r_[previous[-31:], proposals])[31:]
    return dict(All=proposals, Steady=np.where(paused, C.SKIP, proposals))


def trace(folder, written, movie_hash, source, resume_hash):
    meta = json.loads((folder/"info.json").read_text())
    expected = dict(arm=folder.name, source=source, resume_sha256=resume_hash, seed=332, saves=list(SAVES),
                    private=15808, shared=2683392, lr=LR)
    require(set(meta) == set(expected) | {"device", "cuda", "torch"}
            and all(meta[k] == v for k, v in expected.items()), "Changed trial metadata")
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Unexpected training fields")
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(bytes.fromhex(movie_hash), np.uint8),
                                      strict=True)
        np.testing.assert_array_equal(f["chosen"], written, strict=True)
        losses = f["losses"]
    C.validate_costs(losses, written)
    return losses, meta["device"]


def checkpoints(folder, written, ids, initial, ticks=SNAPSHOTS):
    states, previous = {}, initial
    for t in ticks:
        clocks = initial[2]+np.bincount(written[:t], minlength=4)[:3]
        with np.load(folder/f"{t}.npz") as f:
            previous = states[t] = P.snapshot(f, ids, clocks, previous)
    T.equal_state(states[0], initial)
    return states


def paired(out, writes, states, losses):
    diff = np.flatnonzero(writes["All"] != writes["Steady"])
    require(diff.size, "The pause never applied")
    stop = int(diff[0])
    np.testing.assert_array_equal(losses["All"][:stop], losses["Steady"][:stop], strict=True)
    for t in SNAPSHOTS:
        if t > stop:
            break
        T.equal_state(states["All"][t], states["Steady"][t])
        if t in SAVES:
            path = f"test_{t}.npz"
            with np.load(out/"All"/path) as a, np.load(out/"Steady"/path) as b:
                require(set(a) == set(b), "Different forecast layouts")
                for name in a:
                    np.testing.assert_array_equal(a[name], b[name], strict=True)
    return stop+1


def replay(codec, net, base, ids, initial, frames, written, losses, states):
    # A complete first example already exists at tick 1 due to the 31 carried frames.
    prefix, final = T.replay(codec, net, base, ids, initial, frames[:1031],
                             written[:1000], losses[:1000], 500, LR)
    T.equal_state(prefix, states[500])
    T.equal_state(final, states[1000])


def ages(data):
    counts = [data["pairs"]["ages"][str(i)]["all"] for i in range(7)]
    require(all(entry["total"] == 2048 for entry in counts)
            and sum(entry["D"] for entry in counts) == data["D"]["correct"], "Invalid D age counts")
    return [entry["D"] for entry in counts]


def signature(folder, t, version):
    # Invalidate a precheck on any change to its readout, private state or selected routes.
    paths = ("selection.npz", f"{t}.npz", f"test_{t}.npz", f"test_{t}.json")
    return hashlib.sha256((version+"".join(digest(folder/p) for p in paths)).encode()).hexdigest()


def seal(row, key):
    content = json.dumps(row, sort_keys=True, allow_nan=False).encode()
    return dict(row=row, checksum=hashlib.sha256(key.encode()+content).hexdigest())


class Readings:
    """Optionally reuse CPU recounts made while training. Never cache training checks."""

    def __init__(self, model, base, ids, source, cache):
        self.model, self.base, self.ids, self.cache = model, base, ids, cache
        self.inputs = None
        self.cpu, self.decoded = {}, {}
        self.truth = W.targets()
        if cache is not None:
            cache.mkdir(exist_ok=True, parents=True)
            version = hashlib.sha256((source["sha256"]+F.SHA256).encode())
            for path in sorted(Path(__file__).parent.glob("*.py")):
                version.update(path.read_bytes())
            self.version = version.hexdigest()

    def check(self, folder, tick):
        if self.cache is not None:
            token = signature(folder, tick, self.version)
            path = self.cache/f"{folder.name}_{tick}_{token}.json"
            if path.exists():
                value = json.loads(path.read_text())
                require(value == seal(value["row"], token), "Damaged reading cache")
                print("Reused verified reading", folder.name, tick, flush=True)
                return value["row"]
        if self.inputs is None:
            self.inputs = V.probe_inputs(self.model)
        test = folder/f"test_{tick}.npz"
        data = json.loads(test.with_suffix(".json").read_text())
        with np.load(folder/f"{tick}.npz") as snapshot, np.load(folder/"selection.npz") as f:
            np.testing.assert_array_equal(snapshot["indices"], self.ids, strict=True)
            P.probe(test, self.model, self.inputs, self.base, self.ids, snapshot["values"], self.cpu)
            key = {w: f[w+"_route"][SAVES.index(tick)] for w in S.WORLDS}
        row = W.reading(test, data, key, self.decoded, self.truth)
        row.update(d_age=ages(data["Key"]), suffix_age=ages(data["Auto"]), forced_age=ages(data["Second"]))
        if self.cache is not None:
            require(signature(folder, tick, self.version) == token, "Reading changed during check")
            archive(path, seal(row, token), False)
        return row


def classify(labels):
    # The previous recording ended on Discs. Do not discard windows crossing this seam.
    require(labels.ndim == 1 and np.isin(labels, [1, 2]).all(), "Unexpected absence label")
    source = np.r_[np.ones(31, np.uint8), labels]
    changes = np.r_[0, np.cumsum(source[1:] != source[:-1])]
    return changes[31:] != changes[:-31]


def attribution(chosen, labels, mixed):
    return {name: int(np.count_nonzero((chosen == 1) & (labels == world) & (mixed == crossing)))
            for name, world, crossing in (("A", 2, False), ("Discs", 1, False),
                                          ("into_A", 2, True), ("into_Discs", 1, True))}


def changes(state, initial):
    values, _, steps = state
    delta = values.astype(float)-initial[0]
    return dict(steps=steps.tolist(), changed=np.count_nonzero(delta, axis=1).tolist(),
                max_change=np.max(np.abs(delta), axis=1).tolist(),
                l2_change=np.linalg.norm(delta, axis=1).tolist())


def retention(rows):
    require(set(rows) == set(map(str, SAVES)), "Missing reading")
    def scores(row):
        return dict(key=row["auto"]["D"], forced=row["forced"][1]["D"], suffix=row["suffix"]["D"])

    baseline = scores(rows["0"])
    failed, floors = [], []
    for t in SAVES:
        row = rows[str(t)]
        pct = row["auto"]
        passed = pct["joint"] >= 60 and pct["D"] >= 80 and pct["Discs"] >= 45
        require(row["passed"] == passed, "Wrong simultaneous floors")
        drop = {k: baseline[k]-value for k, value in scores(row).items()}
        row["d_drop"] = drop
        row["retained"] = passed and drop["key"] <= 2 and drop["forced"] <= 2
        if not passed:
            floors.append(t)
        if not row["retained"]:
            failed.append(t)
    late = [t for t in failed if t >= 120000]
    worst, first = {}, {}
    for k in baseline:
        t = max(SAVES, key=lambda j: rows[str(j)]["d_drop"][k])
        worst[k] = dict(tick=t, points=rows[str(t)]["d_drop"][k])
        first[k] = next((j for j in SAVES if rows[str(j)]["d_drop"][k] > 0), None)
    return dict(failed=late, failed_any=failed, floor_failed=floors, advance=not late,
                worst_drop=worst, first_loss=first)


def summarize(rows, written, proposals, labels):
    mixed = classify(labels)
    pure, across = [np.bincount(written[ix], minlength=4) for ix in (~mixed, mixed)]
    counts = (pure+across)[:3]
    proposed = attribution(proposals, labels, mixed)
    applied = attribution(written, labels, mixed)
    require(sum(applied.values()) == counts[1] and sum(proposed.values()) == int((proposals == 1).sum()),
            "Missing D proposals or applied writes")
    return dict(rows=rows, updates=int(counts.sum()), counts=counts.tolist(), pure=pure.tolist(),
                mixed=across.tolist(), d_proposals=sum(proposed.values()), d_writes=sum(applied.values()),
                d_proposed_by_type=proposed, d_written_by_type=applied, isolated=bool(counts[1] == 0),
                **retention(rows))


def audit(out, discs, vision, start, prior, cal, parent, cache=None, ticks=None, arm=None):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    read = Readings(model, base, ids, source, cache)
    if ticks is not None:
        require(cache is not None and ticks and len(ticks) == len(set(ticks))
                and set(ticks) <= set(SAVES), "Prechecks require a cache and distinct scheduled readings")
        for name in ARMS if arm is None else (arm,):
            for t in ticks:
                row = read.check(out/name, t)
                print("CPU precheck only", name, t, row["auto"], flush=True)
        return
    require(arm is None, "A full audit always checks both arms")
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Wrong training calibration")
    threshold = bounds["thresholds"]["Maximum"]
    initial, old, high = resume(start, prior, threshold, ids)
    checkpoint = digest(start/"Steady"/"48000.npz")
    frames, labels = recording(out, prior)
    print("Verified starting state, seam and all 240000 new observations", flush=True)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    clips, loss = observations(out, model, frames)
    hashes = {k: hashlib.sha256(x).hexdigest() for k, x in
              (("frames", frames), ("clips", clips), ("loss", loss))}
    print("Verified sampled clip and probe batches, replaying all routing decisions", flush=True)
    selector = selection(out, parent, clips, loss, threshold, old, high)
    writes = masks(old["chosen"], selector["chosen"])
    opening = frames[:1031].copy()
    del frames, clips
    states, losses, devices = {}, {}, {}
    for name, written in writes.items():
        losses[name], devices[name] = trace(out/name, written, hashes["frames"], source, checkpoint)
        states[name] = checkpoints(out/name, written, ids, initial)
    device = B.paired_device(devices)
    first = paired(out, writes, states, losses)
    print("Verified all proposals, clocks, idle states and first disagreement", first, flush=True)
    codec, net = V.initial(vision, "cuda")
    for name, written in writes.items():
        replay(codec, net, base, ids, initial, opening, written, losses[name], states[name])
        print(name, "independent optimizer replay matched at 500 and 1000", flush=True)
    arms = {}
    for name, written in writes.items():
        rows = {}
        for t in SAVES:
            row = read.check(out/name, t)
            row.update(changes(states[name][t], initial))
            row.update(d_proposals=int((selector["chosen"][:t] == 1).sum()),
                       d_writes=int((written[:t] == 1).sum()))
            rows[str(t)] = row
        arms[name] = summarize(rows, written, selector["chosen"], labels)
        print(name, "D proposals, writes, late failures and pass", arms[name]["d_proposals"],
              arms[name]["d_writes"], arms[name]["failed"], arms[name]["advance"], flush=True)
    require(arms["All"]["rows"]["0"] == arms["Steady"]["rows"]["0"], "Unequal starting readings")
    result = dict(arms=arms, device=device, first_difference=first, sha256=hashes,
                  resume_sha256=checkpoint, both=all(arms[k]["advance"] for k in ARMS))
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "discs", "vision", "start", "prior", "cal", "parent"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Private scratch for file-bound CPU readout checks")
    parser.add_argument("--ticks", type=int, choices=SAVES, nargs="+",
                        help="Only precheck these finished readings on CPU, with --cache")
    parser.add_argument("--arm", choices=ARMS, help="Limit a CPU precheck to one arm")
    audit(**vars(parser.parse_args()))
