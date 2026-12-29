"""Task 00503. Compete for six visual slots in the presence of a distracting light."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import cursor_memory as memory
import cursor_patches as patch
from priming_audit import require

SPEC = memory.ROOT / "visual-motor-agent/tasks/00503-cursor-flash.json"
WIDTH = {"Clean": 0, "Single": 1, "Paired": 2}
ARMS = ("Raw", "Median", "Balanced", "Mask", "Random")


def identity(source):
    protocol = json.loads(SPEC.read_text())
    require(memory.digest(SPEC.with_suffix(".md")) == protocol["plan_sha256"], "Changed protocol")
    require(memory.digest(source) == protocol["source"] == patch.SOURCE, "Expected vm486 recordings")
    paths = [Path(m.__file__) for m in (memory, patch)] + [Path(__file__)]
    modules = paths + [p.with_name(p.stem + "_verify.py") for p in paths]
    return dict(spec_sha256=memory.digest(SPEC), source_sha256=patch.SOURCE,
                code={p.stem: memory.digest(p) for p in modules}, numpy=np.__version__)


def lights(n, width):
    """Use only length and flash duration. The clock is common to both orders and packings."""
    require(width in (0, 1, 2), "Unknown illumination")
    active = np.zeros((n, 68), bool)
    if width:
        rng = np.random.default_rng(50300 + width)
        k = 8 // width
        choices = 57 - width - (width + 1)*(k-1)
        for row in active:
            start = np.sort(rng.choice(choices, k, replace=False)) + 8 + np.arange(k)*(width+1)
            row[start[:, None] + np.arange(width)] = True
    return active


def illuminate(frames, width):
    x = frames.copy()
    i, t = np.nonzero(lights(len(x), width))
    x[i, :, t, :4, 8:56] = 255
    return x


def median(groups):
    """Three consecutive pixels in time. Keep the endpoints by repeating the edge frame."""
    seq = groups.reshape(-1, 64, 64, 64)
    a, b, c = seq[:, :-2], seq[:, 1:-1], seq[:, 2:]
    result = seq.copy()
    result[:, 1:-1] = np.clip(b, np.minimum(a, c), np.maximum(a, c))
    return result.reshape(groups.shape)


def balanced(groups):
    """Normalize one energy budget per patch across the whole history. Use int64 throughout the ratio."""
    parts = groups.reshape(-1, 2, 8, 4, 16, 4, 16, 4)
    d = parts.astype(np.int32)*8 - parts.sum(axis=2, keepdims=True, dtype=np.int32)
    energy = np.square(d, out=d).sum((3, 5, 7), dtype=np.int64).reshape(-1, 16, 256)
    total = np.maximum(1, energy.sum(1, keepdims=True))
    # One numerator is bounded by 64 * (7*255)^2 * 2^30 < 2^58.
    energy *= 1 << 30
    energy //= total
    return energy.sum(-1)


def addresses(x, arm):
    """Use only actual observations for ranking. Only Mask receives the privileged location."""
    n = len(x)
    require(x.shape == (n, 2, 2, 16, 4, 64, 64) and x.dtype == np.uint8, "Unexpected visual format")
    require(arm in ARMS, "Unknown allocation")
    out = np.tile(np.arange(16, dtype=np.uint8) // 8, (n, 2, 2, 1))
    rng = np.random.default_rng(50303)
    for i in range(0, n, 4):
        block = x[i:i+4]
        dest = out[i:i+4]
        if arm == "Random":
            keep = np.repeat([rng.permutation(16)[:4] for _ in block], 4, axis=0)
        elif arm == "Balanced":
            keep = np.argsort(-balanced(block), axis=1, kind="stable")[:, :4]
        else:
            if arm == "Median":
                block = median(block)
            if arm == "Mask":
                block = block.copy()
                block[..., :4, 8:56] = 0
            dest[:] = patch.addresses(block, "Adaptive")
            continue
        dest.reshape(-1, 16)[np.arange(len(keep))[:, None], np.sort(keep, axis=1)] = [2, 3, 4, 5]
    return out


def bank(x, ids):
    """All averages and individual slots use the original, unfiltered observations."""
    slots = np.empty((4*len(x), 6, 4, 64, 64), np.uint8)
    groups = x.reshape(-1, 16, 4, 64, 64)
    for row, (history, route) in enumerate(zip(groups, ids.reshape(-1, 16), strict=True)):
        slots[row, 2:] = history[route >= 2]
        for half in (0, 1):
            slots[row, half] = np.rint(history[route == half].mean(0))
    return slots.reshape(len(x), 2, 2, 6, 4, 64, 64)


def materialize(folder, x, arm):
    t = perf_counter()
    ids = addresses(x, arm)
    u = perf_counter()
    values = bank(x, ids)
    v = perf_counter()
    path = folder / (arm + ".bin")
    used = patch.save(path, ids, values)
    w = perf_counter()
    route, stored = patch.restore(path, 6, len(x))
    z = perf_counter()
    np.testing.assert_array_equal(route, ids)
    np.testing.assert_array_equal(stored, values)
    read_start = perf_counter()
    seen = np.concatenate([memory.read_frames(part) for part in np.split(stored, 24)])
    read = memory.unpack(seen, route)
    cases = list(memory.EXAMPLES)
    clips = memory.unpack(stored[cases], route[cases])
    white = memory.unpack((stored[..., :4, 8:56] == 255).all((-1, -2)), route)
    elapsed = dict(selection=u-t, averages=v-u, encode_write=w-v, reload_decode=z-w,
                   check=read_start-z, readout=perf_counter()-read_start)
    record = dict(bytes=path.stat().st_size // (4*len(x)), used_bytes=[min(used), sum(used)/len(used), max(used)],
                  slots=6, record_sha256=memory.digest(path), seconds=elapsed)
    np.savez_compressed(folder / (arm + ".npz"), readings=read, clips=clips)
    memory.write(folder / (arm + ".json"), record)
    print(arm, "used bytes", record["used_bytes"], elapsed, flush=True)
    return read, route, white


def allocation(target, route, white, active):
    """Count the four exact places and whether a lit indicator survives the stored averages."""
    result = {}
    for a, name in enumerate(memory.ALIGN):
        start = (4, 1)[a]
        pulse = active[:, start:start+64].reshape(-1, 16, 4).any(-1)[:, None]
        events = np.zeros((len(target), 2, 64), bool)
        events[:, :, 8-start:64-start] = target[..., 3] != 4
        event = events.reshape(-1, 2, 16, 4).any(-1)
        kept = route[:, :, a] >= 2
        lit = np.broadcast_to(active[:, None, 8:64], white[:, :, a].shape)
        result[name] = dict(event_only=int((kept & event & ~pulse).sum()),
                            flash_only=int((kept & pulse & ~event).sum()),
                            both=int((kept & pulse & event).sum()),
                            neither=int((kept & ~event & ~pulse).sum()),
                            flash_restored=memory.rows(white[:, :, a][lit]))
    return result


def decision(results, condition, arm):
    def counts(c, a):
        return np.array([results[c][a][g]["complete"][0] for g in memory.LAYOUTS])

    clean = counts("Clean", arm)
    mask = counts(condition, "Mask")
    raw = counts(condition, "Raw")
    best = np.maximum(raw, counts(condition, "Random"))
    score = counts(condition, arm)
    gap = mask - raw
    if clean.min() < 137 or (gap.min() >= 29 and (score.min() < 72 or (score <= best).any())):
        return "negative"
    if score.min() >= 137 and (score-best).min() >= 29:
        return "success"
    return "inconclusive"


def preflight(out, source):
    info = identity(source)
    frames = memory.read_arrays(source)["frames"]
    info["direct"] = {}
    for label, width in WIDTH.items():
        folder = out / label
        folder.mkdir(exist_ok=True, parents=True)
        print("Direct control", label, flush=True)
        patch.materialize(folder, patch.windows(illuminate(frames, width)), "Full")
        info["direct"][label] = {ext: memory.digest(folder / ("Full." + ext)) for ext in ("bin", "json", "npz")}
    memory.write(out / "preflight.json", info)


def check_setup(out, source):
    current = identity(source)
    saved = json.loads((out / "preflight.json").read_text())
    require(all(saved[k] == v for k, v in current.items()), "Setup changed, repeat admission")
    for label in WIDTH:
        for ext in ("bin", "json", "npz"):
            require(memory.digest(out / label / ("Full." + ext)) == saved["direct"][label][ext],
                    "Changed direct control")
    return current


def admitted(out, source):
    current = check_setup(out, source)
    evidence = json.loads((out / "setup.json").read_text())
    require(evidence["spec_sha256"] == current["spec_sha256"] and
            evidence["preflight_sha256"] == memory.digest(out / "preflight.json"), "Stale evidence")
    checks, _ = memory.lab()
    spec = json.loads(SPEC.read_text())
    gates = [checks.Requirement(**r) for part in ("input", "control", "measurement") for r in spec[part]]
    observed = {(r["metric"], r["group"]): (r["value"], r["count"]) for r in evidence["observations"]}
    require(len(observed) == len(evidence["observations"]) == len(gates) and
            checks.assess(spec["claim"], gates, observed)["passed"], "Preflight failed")


def evaluate(out, source):
    admitted(out, source)
    target = memory.truth(memory.read_arrays(source))
    results, selections = {}, {}
    for label, width in WIDTH.items():
        folder = out / label
        print(label, flush=True)
        full, x = patch.restore(folder / "Full.bin", 16)
        require((full == np.arange(16)).all(), "Disordered history")
        read = memory.read_arrays(folder / "Full.npz")["readings"]
        results[label] = {"Full": memory.summarize(target, read, full)}
        selections[label] = {}
        active = lights(len(x), width)
        for arm in ARMS:
            read, ix, white = materialize(folder, x, arm)
            if label == "Clean" and arm == "Raw":
                reference = ix
            if arm == "Mask":
                np.testing.assert_array_equal(ix, reference)
            results[label][arm] = metrics = memory.summarize(target, read, ix)
            if arm == "Mask" or (label == "Clean" and arm == "Raw"):
                require(all(v["complete"] == [144, 144] for v in metrics.values()), "Lost vm487 control")
            selections[label][arm] = allocation(target, ix, white, active)
            print(arm, [v["complete"] for v in metrics.values()], selections[label][arm], flush=True)
        del x
    verdicts = {c: {arm: decision(results, c, arm) for arm in ("Median", "Balanced")} for c in ("Single", "Paired")}
    report = dict(setup=memory.digest(out / "setup.json"), results=results, selection=selections,
                  decision=verdicts["Single"]["Median"], descriptive=verdicts)
    memory.write(out / "summary.json", report)
    print("Primary", report["decision"], "all comparisons", verdicts)


if __name__ == "__main__":
    args = patch.arguments(["preflight", "eval"])
    (preflight if args.mode == "preflight" else evaluate)(args.out, args.source)
