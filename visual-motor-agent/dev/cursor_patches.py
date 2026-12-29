"""Task 00502. Store retained cursor observations by exact differences from the first retained frame."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import cursor_memory as prior
from priming_audit import require

SPEC = prior.ROOT / "visual-motor-agent/tasks/00502-cursor-patches.json"
SOURCE = "f1257790bcc1a54899ad591aacf2f11797a607fa1cb0204fb19c239058c8672f"
ARMS, N = prior.ARMS, prior.N


def identity(source):
    protocol = json.loads(SPEC.read_text())
    require(prior.digest(SPEC.with_suffix(".md")) == protocol["plan_sha256"], "Changed plan")
    require(prior.digest(source) == protocol["source"] == SOURCE, "Expected original vm486 recordings")
    return dict(spec_sha256=prior.digest(SPEC), source_sha256=SOURCE, numpy=np.__version__,
                code={name: prior.digest(Path(__file__).with_name(name + ".py"))
                      for name in ("cursor_patches", "cursor_patches_verify",
                                   "cursor_memory", "cursor_memory_verify")})


def windows(frames):
    """Maze, order, packing, group index, frame within group and two image axes."""
    packed = np.stack((frames[:, :, 4:68], frames[:, :, 1:65]), axis=2)
    return packed.reshape(len(frames), 2, 2, 16, 4, 64, 64)


def addresses(x, name):
    """Time allocation from observations only. Every grid contains four raw frames."""
    n = len(x)
    require(x.shape == (n, 2, 2, 16, 4, 64, 64) and x.dtype == np.uint8, "Wrong visual format")
    if name in ("Full", "Mean", "Time", "Random"):
        # Match the original schedule exactly. No positions depend on input values here.
        blank = np.broadcast_to(np.uint8(0), (n, 2, 2, 16, prior.DIM))
        return prior.assignment(blank, name)

    require(name in ("Fixed", "Adaptive"), "Unexpected memory policy")
    scores = np.empty((4*n, 16), np.int64)
    for offset in range(0, len(scores), 16):
        raw = x.reshape(4*n, 2, 8, -1)[offset:offset+16]
        # Multiply centered pixels by eight, avoiding floating point ties. A
        # single square is at most (7*255)^2. Sum the 16,384 terms in int64.
        residual = raw.astype(np.int32) * 8 - raw.sum(2, dtype=np.int32, keepdims=True)
        scores[offset:offset+16] = np.square(residual, out=residual).sum(-1, dtype=np.int64).reshape(-1,16)
    if name == "Fixed":
        ranked = np.argsort(-scores.reshape(-1, 2, 8), axis=2, kind="stable")
        keep = np.column_stack((ranked[:, 0, :2], ranked[:, 1, :2] + 8))
    else:
        keep = np.argsort(-scores, axis=1, kind="stable")[:, :4]
    ids = np.tile(np.arange(16, dtype=np.uint8) // 8, (4*n, 1))
    ids[np.arange(4*n)[:, None], np.sort(keep, axis=1)] = [2, 3, 4, 5]
    return ids.reshape(n, 2, 2, 16)


def reduce(x, name):
    ids = addresses(x, name)
    if name == "Full":
        return ids, x
    slots = ARMS[name]
    values = np.empty((4*len(x), slots, 4, 64, 64), np.uint8)
    for row, (groups, ix) in enumerate(zip(x.reshape(-1, 16, 4, 64, 64), ids.reshape(-1, 16), strict=True)):
        for slot in range(slots):
            part = groups[ix == slot]
            require(len(part), "Empty slot")
            values[row, slot] = part[0] if len(part) == 1 else np.rint(part.mean(axis=0))
    return ids, values.reshape(len(x), 2, 2, slots, 4, 64, 64)


def tiles(images):
    return images.reshape(-1, 16, 4, 16, 4).swapaxes(2, 3).reshape(-1, 256, 16)


def images(tiles4):
    return tiles4.reshape(-1, 16, 16, 4, 4).swapaxes(2, 3).reshape(-1, 64, 64)


def packet(ids, slots):
    """Write only the final retained slot pixels and the lookup map. No unselected reference."""
    size = len(slots)
    require(ids.shape == (16,) and ids.dtype == np.uint8 and ids.max() < size, "Invalid addresses")
    require(slots.shape == (size, 4, 64, 64) and slots.dtype == np.uint8, "Invalid slot pixels")
    patches = tiles(slots)
    changed = (patches[1:] != patches[0]).any(-1)
    masks = np.packbits(changed, axis=-1, bitorder="little")
    raw = ids.tobytes() + slots[0, 0].tobytes() + masks.tobytes() + patches[1:][changed].tobytes()
    budget = 16 + 4096 * size
    require(len(raw) <= budget, "Patch storage overflow")
    return raw.ljust(budget, b"\x00"), len(raw)


def unpack(raw, count):
    """Read one packet independently. Each changed patch is literal, in frame and raster order."""
    require(len(raw) == 16 + 4096*count, "Corrupt packet size")
    ids = np.frombuffer(raw, np.uint8, 16).copy()
    require(ids.max() < count, "Invalid address")
    anchor = np.frombuffer(raw, np.uint8, 4096, offset=16)
    mask_bytes = 32*(4*count - 1)
    masks = np.frombuffer(raw, np.uint8, mask_bytes, offset=4112)
    changed = np.unpackbits(masks, bitorder="little").astype(bool).reshape(-1, 256)
    start = 4112 + mask_bytes
    end = start + 16*int(changed.sum())
    require(end <= len(raw) and not np.frombuffer(raw, np.uint8, offset=end).any(), "Overflow or surplus data")
    rep = np.repeat(tiles(anchor), 4*count, axis=0)
    diff = np.frombuffer(raw, np.uint8, end-start, offset=start).reshape(-1, 16)
    require((diff != rep[1:][changed]).any(axis=1).all(), "Noncanonical literal patch")
    rep[1:][changed] = diff
    return ids, images(rep).reshape(count, 4, 64, 64)


def save(path, ids, values):
    used = []
    with path.open("wb") as f:
        for ix, bank in zip(ids.reshape(-1, 16), values.reshape(-1, values.shape[3], 4, 64, 64), strict=True):
            data, size = packet(ix, bank)
            f.write(data)
            used.append(size)
    return used


def restore(path, count, n=N):
    size = 16 + 4096 * count
    require(path.stat().st_size == n*4*size, "Changed storage budget")
    ids = np.empty((4*n, 16), np.uint8)
    values = np.empty((4*n, count, 4, 64, 64), np.uint8)
    with path.open("rb") as f:
        for i in range(4*n):
            ids[i], values[i] = unpack(f.read(size), count)
    return ids.reshape(n, 2, 2, 16), values.reshape(n, 2, 2, count, 4, 64, 64)


def materialize(out, x, name):
    t = perf_counter()
    routes, slots = reduce(x, name)
    u = perf_counter()
    path = out / (name + ".bin")
    used = save(path, routes, slots)
    v = perf_counter()
    ids, recovered = restore(path, ARMS[name], len(x))
    w = perf_counter()
    np.testing.assert_array_equal(routes, ids)
    np.testing.assert_array_equal(slots, recovered)
    z = perf_counter()
    labels = np.concatenate([prior.read_frames(part) for part in np.split(recovered, 24)])
    readings = prior.unpack(labels, ids)
    sample = list(prior.EXAMPLES)
    clips = prior.unpack(recovered[sample], ids[sample])
    times = dict(selection=u-t, encode_write=v-u, reload_decode=w-v,
                 check=z-w, readout=perf_counter()-z)
    record = dict(bytes=path.stat().st_size // (4*len(x)), used_bytes=[min(used),sum(used)/len(used),max(used)],
                  slots=ARMS[name], record_sha256=prior.digest(path), seconds=times)
    np.savez_compressed(out / (name + ".npz"), readings=readings, clips=clips)
    prior.write(out / (name + ".json"), record)
    print(name, "reserved and used bytes", record["bytes"], record["used_bytes"], times, flush=True)
    return readings, ids


def preflight(out, source):
    info = identity(source)
    out.mkdir(exist_ok=True, parents=True)
    frames = prior.read_arrays(source)["frames"]
    start = perf_counter()
    x = windows(frames)
    info["packing_seconds"] = perf_counter() - start
    materialize(out, x, "Full")
    info["full"] = {ext: prior.digest(out / ("Full." + ext)) for ext in ("bin", "json", "npz")}
    prior.write(out / "preflight.json", info)


def check_setup(out, source):
    current = identity(source)
    saved = json.loads((out / "preflight.json").read_text())
    require(all(saved[k] == v for k, v in current.items()), "Changed setup, repeat the admission checks")
    for ext, sha in saved["full"].items():
        require(prior.digest(out / ("Full." + ext)) == sha, "Changed upstream control")
    return current


def admitted(out, source):
    current = check_setup(out, source)
    evidence = json.loads((out / "setup.json").read_text())
    require(evidence["spec_sha256"] == current["spec_sha256"] and
            evidence["preflight_sha256"] == prior.digest(out / "preflight.json"), "Stale evidence")
    checks, _ = prior.lab()
    spec = json.loads(SPEC.read_text())
    gates = [checks.Requirement(**r) for part in ("input", "control", "measurement") for r in spec[part]]
    items = {(r["metric"],r["group"]): (r["value"],r["count"]) for r in evidence["observations"]}
    require(checks.assess(spec["claim"], gates, items)["passed"], "Preflight failed")


def evaluate(out, source):
    admitted(out, source)
    ids, x = restore(out / "Full.bin", 16)
    require((ids == np.arange(16)).all(), "Unordered direct history")
    expected = prior.truth(prior.read_arrays(source))
    overlap = (expected[:, 0, :, 0] == expected[:, 0, :, 1]).any(axis=1)
    results, by_overlap = {}, {}
    for arm in ARMS:
        if arm == "Full":
            read, ix = prior.read_arrays(out / "Full.npz")["readings"], ids
        else:
            read, ix = materialize(out, x, arm)
        results[arm] = prior.summarize(expected, read, ix)
        exact = (read == expected[:, :, None]).all((1, 2, 3, 4))
        by_overlap[arm] = dict(with_overlap=prior.rows(exact[overlap]), without_overlap=prior.rows(exact[~overlap]))
        print(arm, [row["complete"] for row in results[arm].values()], by_overlap[arm], flush=True)
    report = dict(setup=prior.digest(out / "setup.json"), results=results, overlap=by_overlap,
                  decision=prior.decision(results))
    prior.write(out / "summary.json", report)


def arguments(modes):
    parser = argparse.ArgumentParser(description=__doc__)
    if modes:
        parser.add_argument("mode", choices=modes)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments(["preflight", "eval"])
    (preflight if args.mode == "preflight" else evaluate)(args.out, args.source)
