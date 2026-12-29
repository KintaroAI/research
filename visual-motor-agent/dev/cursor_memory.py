"""Task 00501. Can a fixed visual memory budget follow two rare cursor events?"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

import mazecursor as maze
from mazecursor_eval import decode
import pairedbase
from priming_audit import require
import square_world

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "visual-motor-agent/tasks/00501-cursor-memory.json"
N, CLIPS, DIM = 288, 16, 1024
BATCH = 64
ARMS = dict(Full=16, Mean=2, Time=6, Random=6, Fixed=6, Adaptive=6)
ALIGN = ("aligned", "shifted")
ORDERS = ("move-first", "wall-first")
LAYOUTS = ("crowded", "spread")
# The video, figure and viewer use these mazes in their original order.
EXAMPLES = (0, 1, 96, 97, 192, 193)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


def read_arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def lab():
    # Support the same command from a clean checkout without installing the repo.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from research_lab import preflight, vision
    return preflight, vision


def source(vision):
    protocol = json.loads(SPEC.read_text())
    require(digest(SPEC.with_suffix(".md")) == protocol["plan_sha256"], "Changed plan")
    require(digest(vision / "vision_20000.pt") == protocol["vision"] == pairedbase.VISION,
            "Changed paired vision")
    return dict(spec_sha256=digest(SPEC), vision=protocol["vision"],
                driver=digest(Path(__file__)), torch=str(torch.__version__), numpy=np.__version__,
                threads=torch.get_num_threads())


def positions():
    """Use only maze index and random draws. Positions are independent of the two events."""
    rng = np.random.default_rng(50102)
    options = [(i, j) for i in range(1, 7) for j in range(i + 2, 7)]
    result = np.empty((N, 2), np.int64)
    for i in range(N):
        if i % 2:
            result[i] = rng.integers(1, 7), rng.integers(9, 15)
        else:
            result[i] = options[rng.integers(len(options))]
            if i % 4 == 2:
                result[i] += 8
    return result


def generate():
    """Replay one reverse move and one double wall contact in both possible orders."""
    cases, _ = maze.held_layouts()
    require(len(cases) == N, "Expected all 288 open mazes")
    where = positions()
    lamps = square_world.lights(N * 34, 50101)[:, 0].reshape(N, 34, 8, 8)
    actions = np.full((N, 2, 34), 4, np.int8)
    states = np.empty((N, 2, 35, 3), np.int64)
    frames = np.empty((N, 2, 68, 64, 64), np.uint8)
    for i, ((_, g, mask), path, _, contact) in enumerate(cases):
        j, wall = next((x for x in maze.collisions(path, mask) if x[0] == len(path) - 1), contact)
        start, move = path[j]
        t, u = 2 + 2 * where[i]
        actions[i, 0, t:t+2] = move, move ^ 1
        actions[i, 0, u:u+2] = wall
        permutation = np.arange(34)
        permutation[t:t+2], permutation[u:u+2] = [u, u+1], [t, t+1]
        actions[i, 1] = actions[i, 0, permutation]
        for order in range(2):
            lights = lamps[i, permutation] if order else lamps[i]
            states[i, order, 0] = start, g, mask
            for k, (action, light) in enumerate(zip(actions[i, order], lights, strict=True)):
                old = states[i, order, k]
                new = maze.move(old[0], action, mask), g, mask
                states[i, order, k + 1] = new
                frames[i, order, 2*k] = maze.frame(old, action, light)
                frames[i, order, 2*k + 1] = maze.frame(new, action, light)
            require(new == (start, g, mask), "Changed endpoint")
    return dict(frames=frames, states=states, actions=actions, where=where)


def truth(data):
    """Columns mean cursor, target, wall bits, action. Only rows 8..63 get scored."""
    states = data["states"]
    pairs = np.stack((states[:, :, :-1], states[:, :, 1:]), axis=3)
    actions = data["actions"].repeat(2, axis=2)
    return np.concatenate((pairs.reshape(N, 2, 68, 3), actions[..., None]), axis=-1)[:, :, 8:64]


def read_frames(pixels):
    """Return a record for each frame. A tie cannot look like a valid move."""
    sums = np.stack([pixels[..., 4:12, x:x+8].sum((-1, -2), dtype=np.int32)
                     for x in square_world.X], -1)
    winner = sums.argmax(-1)
    winner[(sums == sums.max(-1, keepdims=True)).sum(-1) > 1] = -1
    return np.concatenate((decode(pixels), winner[..., None]), -1)


@torch.inference_mode()
def encode(codec, frames):
    # Layout throughout the study is maze, order, alignment, time, coordinates.
    packed = np.stack((frames[:, :, 4:68], frames[:, :, 1:65]), 2)
    clips = torch.from_numpy(packed.reshape(-1, 4, 64, 64))
    parts = [codec.codes(batch) for batch in clips.split(BATCH)]
    z = torch.cat(parts).numpy()
    require(z.shape[1:] == (1, 64, 4, 4) and np.isfinite(z).all(), "Bad code")
    return z.reshape(N, 2, 2, CLIPS, DIM)


def assignment(x, name):
    """Return only a time-to-slot lookup. No game labels enter this function."""
    n = len(x)
    require(x.shape == (n, 2, 2, 16, DIM), "Expected grouped cursor codes")
    shape = x.shape[:-1]
    time = np.arange(CLIPS, dtype=np.uint8)
    if name in ("Full", "Mean", "Time"):
        base = dict(Full=time, Mean=time // 8, Time=time // 8 * 3 + (time % 8) // 3)
        return np.broadcast_to(base[name], shape).copy()

    ix = np.broadcast_to(time // 8, shape).copy().reshape(-1, 16)
    if name == "Random":
        rng = np.random.default_rng(50103)
        ids = np.array([[rng.permutation(8)[:2], rng.permutation(8)[:2] + 8] for _ in range(n)])
        selected = np.repeat(ids.reshape(n, 4), 4, axis=0)
    else:
        require(name in ("Fixed", "Adaptive"), "Unknown selector")
        groups = x.reshape(-1, 2, 8, DIM).astype(np.float64)
        groups -= groups.mean(axis=2, keepdims=True)
        scores = np.square(groups, out=groups).sum(-1)
        if name == "Fixed":
            local = np.argsort(-scores, axis=2, kind="stable")[:, :, :2]
            selected = np.concatenate((local[:, 0], local[:, 1] + 8), axis=1)
        else:
            selected = np.argsort(-scores.reshape(-1, 16), axis=1, kind="stable")[:, :4]
    ix[np.arange(len(ix))[:, None], np.sort(selected, axis=-1)] = np.arange(2, 6)
    return ix.reshape(shape)


def bank(x, name):
    """Each grid contributes once. Exact positions are excluded from remainder means."""
    routes = assignment(x, name)
    if name == "Full":
        return routes, x
    slots = ARMS[name]
    group = routes.reshape(-1, 16, 1) == np.arange(slots)
    counts = group.sum(axis=1)
    require((counts > 0).all(), "Empty memory slot")
    sums = np.einsum("bts,btd->bsd", group, x.reshape(-1, 16, DIM), dtype=np.float64)
    values = (sums / counts[:, :, None]).astype(np.float32)
    return routes, values.reshape(*routes.shape[:-1], slots, DIM)


def serialize(path, routes, values):
    """Each record contains exactly 16 lookup bytes followed by the little-endian FP32 grids."""
    values = np.ascontiguousarray(values, dtype="<f4")
    payload = values.reshape(len(routes), 2, 2, -1).view("u1")
    np.concatenate((routes, payload), axis=3).tofile(path)


def restore(path, slots, count=N):
    raw = np.fromfile(path, dtype=np.uint8).reshape(count, 2, 2, 16 + slots * 4 * DIM)
    ix = raw[..., :16].copy()
    values = raw[..., 16:].copy().view("<f4").reshape(count, 2, 2, slots, DIM)
    require((ix < slots).all() and np.isfinite(values).all(), "Bad memory record")
    return ix, values


@torch.inference_mode()
def paint(codec, stored):
    rows = torch.from_numpy(stored.reshape(-1, 1, 64, 4, 4))
    pixels = []
    for batch in rows.split(BATCH):
        y = codec.paint(batch)
        require(torch.isfinite(y).all(), "Invalid read")
        pixels.append((255 * y).round().clamp_(0, 255).byte().numpy())
    return np.concatenate(pixels).reshape(*stored.shape[:-1], 4, 64, 64)


def unpack(bank_data, routes):
    """Return 56 scored frames in both alignments from the stored records alone."""
    n = len(routes)
    flat_bank = bank_data.reshape(4 * n, bank_data.shape[3], *bank_data.shape[4:])
    selected = flat_bank[np.arange(4 * n)[:, None], routes.reshape(-1, CLIPS)]
    f = selected.reshape(n, 2, 2, 64, *bank_data.shape[5:])
    return np.stack((f[:, :, 0, 4:60], f[:, :, 1, 7:63]), axis=2)


def materialize(out, codec, x, name):
    """Write the compressed representation, reload it, then score the actual frozen reader."""
    path = out / (name + ".bin")
    t = perf_counter()
    routes, values = bank(x, name)
    u = perf_counter()
    serialize(path, routes, values)
    ix, stored = restore(path, ARMS[name])
    np.testing.assert_array_equal(routes, ix)
    np.testing.assert_array_equal(values, stored)
    v = perf_counter()
    pixels = paint(codec, stored)
    w = perf_counter()
    labels = np.concatenate([read_frames(part) for part in np.split(pixels, 24)])
    readings = unpack(labels, ix)
    elapsed = dict(selection=u-t, save_reload_check=v-u, decode=w-v, readout=perf_counter()-w)
    rec = dict(bytes=path.stat().st_size // (4*N), stored_grids=ARMS[name],
               record_sha256=digest(path), pixels_sha256=hashlib.sha256(pixels).hexdigest(),
               seconds=elapsed)
    clips = unpack(pixels[list(EXAMPLES)], ix[list(EXAMPLES)])
    np.savez_compressed(out / (name + ".npz"), readings=readings, clips=clips)
    write(out / (name + ".json"), rec)
    print(name, "bytes per history", rec["bytes"], "seconds", elapsed, flush=True)
    return readings, ix


def rows(mask):
    return [int(mask.sum()), int(mask.size)]


def summarize(expected, read, routes):
    """Exact credit requires the correct lamp and all 36 cells in each requested frame."""
    matches = read == expected[:, :, None, :, :]
    good = matches.all(-1)
    per_history = good.all(-1)
    correct = per_history.all((1, 2))
    moving = expected[:, :, 0::2, 0] != expected[:, :, 1::2, 0]
    clicks = expected[:, :, 0::2, 3] == 4
    overlap = (expected[..., 0] == expected[..., 1]).reshape(N, 2, 28, 2).any(-1)
    event = expected[..., 3] != 4
    # Number of input positions using each assigned slot, independent of its index.
    indiv = (routes[..., :, None] == routes[..., None, :]).sum(-1) == 1
    group_id = np.broadcast_to(np.arange(16)[:, None], (16, 4))
    slot = np.stack([group_id.ravel()[a:a+56] for a in (4, 7)])
    kept = np.take_along_axis(indiv, slot[None, None], axis=-1)

    result = {}
    for i, label in enumerate(LAYOUTS):
        s = slice(i, None, 2)
        by_pack = {}
        for j, mode in enumerate(ALIGN):
            valid = good[s, :, j]
            pair = valid.reshape(N//2, 2, 28, 2).all(-1)
            exact = matches[s, :, j]
            both = (valid | ~event[s]).all(-1)
            by_pack[mode] = dict(
                clips=rows(valid.all(-1)), both_orders=rows(valid.all((1, 2))),
                moved=rows(pair[moving[s]]), blocked=rows(pair[~moving[s] & ~clicks[s]]),
                missed=rows(pair[clicks[s]]), overlap=rows(pair[overlap[s]]),
                cursor=rows(exact[..., 0]), goal=rows(exact[..., 1]),
                walls=rows(exact[..., 2]), lamp=rows(exact[..., 3]),
                event_exact=rows(both), event_preserved=rows(kept[s, :, j][event[s]]),
                false_idle=rows(~valid[~event[s]]))
        result[label] = dict(complete=rows(correct[s]), detail=by_pack)
    return result


def decision(results):
    def exact(arm, group):
        return results[arm][group]["complete"][0]
    def strongest(group):
        return max(exact(arm, group) for arm in ("Time", "Random", "Fixed"))
    crowded, spread = [exact("Adaptive", group) for group in LAYOUTS]
    gain, penalty = crowded - strongest("crowded"), strongest("spread") - spread
    if min(crowded, spread) >= 116 and gain >= 29 and penalty <= 7:
        return "success"
    if min(crowded, spread) < 72 or (gain <= 0 and strongest("crowded") < 116):
        return "negative"
    return "inconclusive"


def preflight(out, codec, info):
    out.mkdir(parents=True, exist_ok=True)
    data = generate()
    raw = out / "source.npz"
    np.savez_compressed(raw, **data)
    t = perf_counter()
    x = encode(codec, data["frames"])
    info.update(encode_seconds=perf_counter()-t, source_sha256=digest(raw))
    materialize(out, codec, x, "Full")
    info.update(full={ext: digest(out / ("Full." + ext)) for ext in ("bin", "json", "npz")})
    write(out / "preflight.json", info)


def verified_inputs(out, info):
    source_info = json.loads((out / "preflight.json").read_text())
    gate = json.loads((out / "setup.json").read_text())
    require(all(source_info[k] == v for k, v in info.items()), "Repeat prerequisites after changes")
    require(digest(out / "source.npz") == source_info["source_sha256"], "Changed inputs")
    for ext, value in source_info["full"].items():
        require(digest(out / ("Full." + ext)) == value, "Direct control changed")
    require(gate["spec_sha256"] == info["spec_sha256"] and
            gate["preflight_sha256"] == digest(out / "preflight.json") and
            gate["verifier"] == digest(Path(__file__).with_name("cursor_memory_verify.py")),
            "Evidence does not bind to this setup")
    checks, _ = lab()
    spec = json.loads(SPEC.read_text())
    rules = [checks.Requirement(**r) for kind in ("input", "control", "measurement") for r in spec[kind]]
    obs = {(r["metric"], r["group"]): (r["value"], r["count"]) for r in gate["observations"]}
    result = checks.assess(spec["claim"], rules, obs)
    require(result["passed"], "Upstream checks failed, do not evaluate compressed memories")
    return source_info


def evaluate(out, codec, info):
    verified_inputs(out, info)
    full_ix, x = restore(out / "Full.bin", 16)
    require((full_ix == np.arange(16)).all(), "Unordered direct control")
    expected = truth(read_arrays(out / "source.npz"))
    results = {}
    for name in ARMS:
        if name == "Full":
            labels, routes = read_arrays(out / "Full.npz")["readings"], full_ix
        else:
            labels, routes = materialize(out, codec, x, name)
        results[name] = summarize(expected, labels, routes)
        print(name, {group: r["complete"] for group, r in results[name].items()}, flush=True)
    report = dict(setup=digest(out / "setup.json"), results=results, decision=decision(results))
    write(out / "summary.json", report)


def arguments(modes):
    parser = argparse.ArgumentParser(description=__doc__)
    if modes:
        parser.add_argument("mode", choices=modes)
    for arg in ("out", "vision"):
        parser.add_argument("--" + arg, type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments(["preflight", "eval"])
    torch.use_deterministic_algorithms(True)
    model, _ = pairedbase.initial(args.vision, "cpu")
    entry = preflight if args.mode == "preflight" else evaluate
    entry(args.out, model, source(args.vision))
