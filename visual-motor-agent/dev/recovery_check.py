"""Read-only CPU audit of task 00272, independent of the recovery experiment code.

Rebuild the episode sequence, verify exact overlap with the source training
traces and check the next loss at each live reading. Recount every scored
target and replay sampled forecasts, including the full video examples.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
import torch

import balance_check as B
import cross_check as X
import recall_check as R
import revisit_check as V
import shift_check as C
import trace_check as T
from folio_check import require


ARMS = ("Quarter", "Split", "Slow")
JOBS = ("Main", "Early", "History")
DELAYS = ("0", "500", "2000", "10000")
TIMES = ("pre", *DELAYS)
FORK = 900480
BEGIN, END, STOP = 492, 2050, 2070
SAVES = (*V.schedule("Visits")[1], 789000)
# SHA256 of the binary digests of parent training.npz, summary.json and
# each required live and slow checkpoint, by SmallReplay, DualReplay, Visits
# then sorted path within each parent.
PARENTS = "7c8824801631bad304a56ae9fd13b0e7b28f1a9d1fb01e865cc19225b73d2bfd"
SAMPLE_A = np.array([0, 19, 51, 83, 115])
SAMPLE_MOTION = np.r_[0, np.arange(19, 1024, 64)]
SHAPES = {"A": (7, 128, 64, 64), "Discs": (1024, 64, 64),
          "A_video": (7, 8, 64, 64), "Discs_video": (8, 64, 64)}


def keys():
    for arm in ARMS:
        for j in range(1, 26):
            for suffix in TIMES:
                yield arm, j, suffix


def label(arm, j, suffix):
    return f"{arm}_{j:02}_{suffix}"


def episode(j, suffix):
    """Index of the next episode in the complete trajectory at this reading."""
    return 82*j + (-2 if suffix == "pre" else int(suffix)//500)


def plan():
    first = T.schedule("Replay")[0]
    rest = V.schedule("Visits")[0]
    result = first + rest + [("A", k) for k in range(3920, 3940)]
    assert len(result) == STOP
    return result


def indices(job):
    if job == "Main":
        return np.arange(BEGIN, STOP, dtype=np.int64)
    require(job in ("Early", "History"), "Unknown training job")
    visits = np.arange(1, 7 if job == "Early" else 26, dtype=np.int64)
    return (82*visits[:, None] + np.arange(-2, 20)).ravel()


def sources(job, folders):
    """Absolute episode, parent path and local tick for each independent start."""
    small, dual, visits = folders
    if job == "Main":
        return [(BEGIN, small, 246000)]
    rows = []
    for j in range(1, 7 if job == "Early" else 26):
        n = episode(j, "pre")
        path = small if job == "Early" else dual if j <= 6 else visits
        rows.append((n, path, 500*(n if j <= 6 else n-BEGIN)))
    return rows


def known(arm, j, suffix, out, folders):
    """Return a matching archived checkpoint, if present, for a visit reading."""
    small, dual, visits = folders
    if suffix != "pre" and not (suffix == "0" and j in (6, 25)):
        if (arm, j, suffix) != ("Quarter", 25, "10000"):
            return None
    tick = 500*episode(j, suffix)
    if j <= 6:
        return (small if arm == "Quarter" else dual), tick
    return (out/"Main" if arm == "Quarter" else visits), tick-500*BEGIN


def parents(folders):
    digest = hashlib.sha256()
    for path, ticks in zip(folders, (T.schedule("Replay")[1], T.schedule("Replay")[1],
                                     V.schedule("Visits")[1]), strict=True):
        files = [path/"training.npz", path.parent/"summary.json", *(path/f"{t}.pt" for t in ticks)]
        if path.name != "SmallReplay":
            files.extend(path/f"slow_{t}.pt" for t in ticks)
        for source in sorted(files):
            digest.update(bytes.fromhex(V.fingerprint(source)))
    require(digest.hexdigest() == PARENTS, "Wrong parent checkpoint, score or trace")


def source_rows(job, folders):
    rows = []
    for ep, path, tick in sources(job, folders):
        f = path/f"{tick}.pt"
        state = C.F.load(f)
        step = FORK + 469*ep
        require(state["tick"] == tick and state["updates"] == step
                and state["base_sha256"] == C.F.SHA256, "Wrong source model or clock")
        row = dict(arm=path.name, tick=tick, episode=ep, updates=step, sha256=V.fingerprint(f))
        if job == "History":
            row["slow_sha256"] = V.fingerprint(path/f"slow_{tick}.pt")
        rows.append(row)
    return rows


def trace(folder, cfg, folders):
    job = folder.name
    info = json.loads((folder/"info.json").read_text())
    expected = dict(job=job, seed=1, base_sha256=C.F.SHA256, model=cfg, frames_sha256=X.TAPE,
                    device="NVIDIA GeForce RTX 4090", sources=source_rows(job, folders),
                    saves=list(SAVES) if job == "Main" else [], lr=3.e-5 if job == "History" else 7.5e-6,
                    memory=dict(slow=3000, decay=1000) if job == "History" else None)
    for k, v in expected.items():
        require(k in info and info[k] == v, f"{job} wrong {k}")
    seq = indices(job)
    with np.load(folder/"training.npz", allow_pickle=False) as data:
        require(set(data.files) == {"sha256", "episode", "losses"}, "Unexpected training fields")
        np.testing.assert_array_equal(data["episode"], seq, strict=True)
        hashes, losses = data["sha256"], data["losses"]
    require(hashes.shape == (len(seq), 32) and hashes.dtype == np.uint8, "Wrong episode hashes")
    require(losses.shape == (len(seq)*469, 2) and losses.dtype == np.float32
            and np.isfinite(losses).all() and (losses >= 0).all(), "Bad loss trace")
    return hashes, losses.reshape(-1, 469, 2)


def overlap(traces, earlier, original, visits):
    """Compare every overlapping loss, including the 20 A episodes after visit six."""
    quarter = np.concatenate((earlier, traces["Main"]))
    split = np.concatenate((original, visits))
    np.testing.assert_array_equal(traces["Early"], quarter[indices("Early")], strict=True)
    sampled = indices("History")
    np.testing.assert_array_equal(traces["History"][sampled < END], split[sampled[sampled < END]], strict=True)
    return {"Quarter": quarter, "Split": np.concatenate((split, traces["History"][-20:]))}


def training(out, model, tape, folders):
    parents(folders)
    small, dual, visits = folders
    traces = {job: trace(out/job, model.cfg, folders) for job in JOBS}
    expected = {f"{t}.pt" for t in SAVES}
    require({p.name for p in (out/"Main").glob("*.pt")} == expected, "Unexpected Main checkpoints")
    start = C.F.load(small/"246000.pt")
    _, previous, prior = R.initial(out/"Main", start, False)
    require(prior == FORK+BEGIN*469, "Wrong initial optimizer step")
    stream = hashlib.sha256()
    hashes = np.empty((STOP, 32), np.uint8)
    for i, (rule, number) in enumerate(plan()):
        frames = B.frames(rule, number, tape)
        hashes[i] = np.frombuffer(hashlib.sha256(frames).digest(), np.uint8)
        if i >= BEGIN:
            stream.update(frames)
            tick = 500*(i+1-BEGIN)
            if tick in SAVES:
                _, previous = C.checkpoint(out/"Main", "Pixels", tick, prior, stream.hexdigest(), previous)
    for job, (recorded, _) in traces.items():
        np.testing.assert_array_equal(recorded, hashes[indices(job)], strict=True)
    historical = []
    for folder, ix in ((small, slice(0, BEGIN)), (dual, slice(0, BEGIN)), (visits, slice(BEGIN, END))):
        with np.load(folder/"training.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["sha256"], hashes[ix], strict=True)
            historical.append(data["losses"].reshape(-1, 469, 2))
    full = overlap({job: data[1] for job, data in traces.items()}, *historical)
    print("Matched all input streams, source states, clocks and recorded loss overlaps.", flush=True)
    return full


def weights(out, key, folders):
    arm, j, suffix = key
    w = C.F.load(out/"weights"/f"{label(*key)}.pt")
    require(isinstance(w, torch.Tensor) and w.dtype == torch.float32 and w.shape == (C.F.PARAMETERS,)
            and torch.isfinite(w).all(), f"Invalid predictor at {key}")
    ref = known(arm, j, suffix, out, folders)
    if ref is not None:
        folder, tick = ref
        if arm == "Slow":
            original = C.F.load(folder/f"slow_{tick}.pt").float()
        else:
            original = C.F.load(folder/f"{tick}.pt")["weights"]
        require(torch.equal(w, original), f"Changed predictor at {key}")
    return w


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        require(set(data.files) == set(SHAPES), f"Unexpected images at {path}")
        pixels = {k: data[k] for k in SHAPES}
    for name, shape in SHAPES.items():
        x = pixels[name]
        require(x.dtype == np.uint8 and x.shape == shape, f"Wrong {name} at {path}")
    np.testing.assert_array_equal(pixels["A_video"][:, 6], pixels["A"][:, 0])
    np.testing.assert_array_equal(pixels["Discs_video"][7], pixels["Discs"][0])
    return pixels


def letters(frames, answers):
    """Identify all tiles by integer template error independently of the scorer."""
    target, last, other = answers
    cells = np.broadcast_to(np.arange(16), target.shape)
    ids, clear = C.F.read_pixels(frames, cells)
    return C.counts(target, ids, clear, last, other)


def template(thing):
    """Cache the immutable translated-disc matcher for the 375 readings."""
    require(thing["ok"].all() and thing["wrap"] and thing["axis"] == "xy", "Unexpected Discs world")
    return (thing["B"].astype(np.int16), int(thing["paint"]), thing["paintable"],
            np.fft.rfft2(thing["shape"].astype(np.float64)).conj())


def detect(images, target):
    """An equal best fit within two pixels beats any more distant match."""
    bg, grey, paint, spectrum = target
    offsets = np.arange(-8, 9)
    near = offsets[:, None]**2+offsets[None, :]**2 <= 4
    correct, missing = 0, 0
    for i in range(0, len(images), 64):
        block = slice(i, i+64)
        x = images[block].astype(np.int16)
        advantage = (np.abs(x-bg[block])-np.abs(x-grey))*paint
        # All pixel costs are integers. Round away FFT roundoff before tie-breaking.
        score = np.fft.irfft2(np.fft.rfft2(advantage.astype(np.float64))*spectrum[block])
        region = np.rint(score[:, offsets[:, None], offsets])
        best = region.max(axis=(1, 2))
        correct += np.count_nonzero((best > 0) & (region[:, near].max(1) == best))
        missing += np.count_nonzero(best <= 0)
    return int(correct), int(missing)


def motion(images, templates):
    def counts(n, h, m):
        return dict(n=n, hits=h, misses=m, held=h/n, lost=m/n)

    results = {}
    blocks = np.split(images, 4)
    for kind in ("food", "poison"):
        per = {}
        for block, (seed, objects) in zip(blocks, templates.items(), strict=True):
            readings = [detect(block, target) for target in objects[kind]]
            require(len(readings) == 2 and len(block) == 256, "Wrong target count")
            per[str(seed)] = counts(512, *map(sum, zip(*readings)))
        row = counts(2048, sum(r["hits"] for r in per.values()), sum(r["misses"] for r in per.values()))
        results[kind] = dict(row, recordings=per)
    return results


@torch.inference_mode()
def exam(model):
    past, future, last, _, opposite = X.letters("A")
    answers = C.IDS[future[:, :, 6]], C.IDS[last], C.IDS[opposite]
    templates = {}
    histories = []
    for recording in X.recordings():
        e, start = recording.regular()
        objects = recording.things(e, start+8)
        templates[recording.seed] = {k: [template(o) for o in objects if o["kind"] == k]
                                     for k in ("food", "poison")}
        sample = SAMPLE_MOTION[SAMPLE_MOTION//256 == len(histories)] % 256
        histories.append(recording.frames[e[sample, None], start[sample, None]+np.arange(-23, 1)])
    require(tuple(templates) == (1001, 3001, 3002, 3003), "Wrong exam recordings")
    grids = C.pixels(past[:, SAMPLE_A]).reshape(-1, 24, 64, 64)
    codes = model.codes(torch.from_numpy(np.concatenate([grids, *histories])))
    return answers, templates, codes


def recount(path, answers, templates):
    data = archive(path)
    a = letters(data["A"], answers)
    d = motion(data["Discs"], templates)
    row = dict(A=a, Discs=d, pct=dict(A=100*a["correct"]/14336, Discs=100*d["food"]["hits"]/2048))
    samples = data["A"][:, SAMPLE_A], data["Discs"][SAMPLE_MOTION], data["A_video"], data["Discs_video"]
    return row, samples


@torch.inference_mode()
def predict(model, codes, samples):
    """Compare sampled scored frames and all saved video frames with CPU inference."""
    z = codes[:, -1:] + model.predictor.ahead_block(codes)
    predicted = (model.paint(z)*255).round().clamp_(0, 255).numpy()
    n = 7*len(SAMPLE_A)
    letters = predicted[:n].reshape(7, -1, 8, 64, 64)
    discs = predicted[n:]
    decoded = letters[:, :, 6], discs[:, 7], letters[:, 0], discs[0]
    errors = [np.sqrt(((x-y)**2).mean()) for x, y in zip(decoded, samples, strict=True)]
    require(np.isfinite(errors).all() and max(errors) < 1., f"CPU forecast mismatch {errors}")
    return float(max(errors))


def old_rows(folders):
    """Recover the starting counts and all common readings from archived studies."""
    earlier = [json.loads((folder.parent/"summary.json").read_text())["arms"] for folder in folders]
    rows = {}
    fork = None
    for i, name, arm in ((0, "SmallReplay", "Quarter"), (1, "DualReplay", "Split"),
                         (2, "Visits", "Split"), (2, "VisitSlow", "Slow")):
        record = earlier[i][name]
        for tick in record["saves"]:
            k = f"forecast_{tick}"
            letter = record["results"]["A"][k]["plus7"]["external"]
            discs = record["results"]["Discs"][k]
            row = dict(A=letter, Discs=discs,
                       pct=dict(A=100*letter["correct"]/14336, Discs=100*discs["food"]["hits"]/2048))
            require(row["pct"] == record["checkpoints"][str(tick)]["pct"], "Bad archived rate")
            global_tick = tick+(246000 if i == 2 else 0)
            if global_tick == 0:
                require(fork is None or fork == row, "Mismatched original scores")
                fork = row
                continue
            j, offset = divmod(global_tick+1000, 41000)
            require(offset in (0, 1000), "Unexpected previous checkpoint")
            key = arm, j, "pre" if offset == 0 else "0"
            require(key not in rows or rows[key] == row, "Changed visit-six endpoint")
            rows[key] = row
    diagnostic = folders[1].parent/"diagnostic"/"summary.json"
    if diagnostic.is_file():
        old = json.loads(diagnostic.read_text())
        require(old["0"] == fork["Discs"] and old["246000"] == rows["Slow", 6, "0"]["Discs"],
                "Earlier slow-only controls disagree")
        rows["Slow", 6, "pre"] = dict(Discs=old["245000"])
    return fork, rows


def forecasts(out, model, tape, folders, losses, workers):
    names = {label(*key) for key in keys()}
    for kind, extension in (("weights", "pt"), ("forecasts", "npz")):
        require({p.stem for p in (out/kind).glob(f"*.{extension}")} == names, f"Wrong set of {kind}")
    fork, references = old_rows(folders)
    stream = plan()
    answers, templates, codes = exam(model)
    result = {k: {} for k in ARMS}

    def read(key):
        return recount(out/"forecasts"/f"{label(*key)}.npz", answers, templates)

    worst = 0.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for key, (row, samples) in zip(keys(), pool.map(read, keys()), strict=True):
            arm, j, suffix = key
            for k, value in references.get(key, {}).items():
                require(row[k] == value, f"{key} differs from archived {k} counts")
            w = weights(out, key, folders)
            torch.nn.utils.vector_to_parameters(w, model.predictor.parameters())
            ep = episode(j, suffix)
            if arm != "Slow" and ep < STOP:
                frames = B.frames(*stream[ep], tape)
                C.F.loss_probe(model, frames[:32].copy(), losses[arm][ep, 0])
            worst = max(worst, predict(model, codes, samples))
            result[arm].setdefault(str(j), {})[suffix] = row
            if suffix == DELAYS[-1] and j % 5 == 0:
                print(arm, "through visit", j, "largest sampled forecast RMSE", round(worst, 5), flush=True)
    return fork, result


def summarize(rows):
    """Distinguish the first recovery after a decline from the final 10k reading."""
    visits = {}
    first, below = {}, []
    for j in range(1, 26):
        source = rows[str(j)]
        start = source["pre"]
        trajectory = {"pre": start}
        for delay in DELAYS:
            point = source[delay]
            change = {k: point["pct"][k]-start["pct"][k] for k in R.TESTS}
            trajectory[delay] = dict(point, delta=change)
        visits[str(j)] = trajectory
        if trajectory["0"]["delta"]["Discs"] <= -5:
            recovered = [int(d) for d in DELAYS[1:] if trajectory[d]["delta"]["Discs"] >= -2]
            first[str(j)] = min(recovered, default=None)
            if 10000 not in recovered:
                below.append(j)

    def means(group):
        return {d: {k: statistics.fmean(visits[j][d]["delta"][k] for j in group)
                    for k in R.TESTS} for d in DELAYS}

    counts = {d: list(first.values()).count(int(d)) for d in DELAYS[1:]}
    counts["none"] = list(first.values()).count(None)
    recovery = dict(declines=[int(s) for s in first], first=first, counts=counts, below_10000=below,
                    means=means(first) if first else None)
    return dict(visits=visits, means=means(visits), recovery=recovery)


def decision(fork, arms):
    result = {}
    for arm in ARMS:
        rows = arms[arm]["visits"]
        pre = [rows[str(i)]["pre"]["pct"] for i in range(1, 26)]
        a = [x["A"] for x in pre]
        # Preserve the original measurement times, even though extra
        # follow-ups are now available throughout each visit.
        a.extend([fork["pct"]["A"], rows["6"]["0"]["pct"]["A"], rows["25"]["0"]["pct"]["A"]])
        food = [x["Discs"] for x in pre]
        start, end = statistics.fmean(food[5:10]), statistics.fmean(food[20:25])
        result[arm] = dict(worst_food_pct=min(food), minimum_a_pct=min(a), mean_6_10=start,
                           mean_21_25=end, final_food_pct=food[-1], final_a_pct=pre[-1]["A"],
                           protective=fork["pct"]["Discs"]-min(food) <= 10 and fork["pct"]["A"]-min(a) <= 5,
                           sustained=start-end <= 5)
    diff = {k: result["Quarter"][k]-result["Split"][k]
            for k in ("worst_food_pct", "final_food_pct", "mean_21_25", "final_a_pct")}
    return dict(arms=result, quarter_minus_split_pp=diff, absolute_pp={k: abs(v) for k, v in diff.items()},
                competitive=min(diff.values()) >= -5)


def check(out, small, dual_replay, visits, vision, tape, workers=5):
    folders = small/"SmallReplay", dual_replay/"DualReplay", visits/"Visits"
    model = C.F.initial(vision)
    recording = R.tape_frames(tape, False)[0]
    losses = training(out, model, recording, folders)
    fork, rows = forecasts(out, model, recording, folders, losses, workers)
    computed = {arm: summarize(values) for arm, values in rows.items()}
    report = json.loads((out/"summary.json").read_text())
    require(report["fork"] == fork and set(report["arms"]) == set(ARMS), "Changed starting scores or arms")
    for arm, values in computed.items():
        saved = report["arms"][arm]
        for key, row in values["visits"].items():
            require(saved["visits"][key] == row, f"Wrong {arm} counts or changes on visit {key}")
        require(saved == values, f"Wrong {arm} recovery or mean changes")
    require(report["decision"] == decision(fork, computed), "Wrong comparison or decision")
    print("Verified the 375 frozen readings, sampled loss and prediction replays, all visit comparisons, "
          "recovery and decisions.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "vision", "tape", "small", "dual-replay", "visits"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    torch.set_num_threads(6)
    check(**vars(parser.parse_args()))
