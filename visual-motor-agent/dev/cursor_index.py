"""Task 00504. Exact visual histories with questions chosen after storage."""
import json
from pathlib import Path
import resource
from time import perf_counter
import zlib

import numpy as np

from boardvision_scores import templates
import cursor_flash as flash
import cursor_index_codec as codec
import cursor_memory as memory
import cursor_patches as patch
from priming_audit import require

SPEC = memory.ROOT / "visual-motor-agent/tasks/00504-cursor-index.json"
N = 4*memory.N
LAMPS = tuple(16*y+x for y in (1, 2) for x in range(2, 14))
BAR = tuple(range(2, 14))
FAMILIES = dict(all=slice(None), point=slice(8), command=8, address=9, bar=10, cell=11)


def identity(source):
    spec = json.loads(SPEC.read_text())
    require(memory.digest(SPEC.with_suffix(".md")) == spec["plan_sha256"], "Changed task")
    require(memory.digest(source) == spec["source"] == patch.SOURCE, "Changed V486 source")
    code = ["cursor_index", "cursor_index_verify", "cursor_index_codec", "cursor_index_media",
            "boardvision_scores", "square_world", "mazecursor_eval", "mazecursor_verify"]
    for base in ("cursor_memory", "cursor_patches", "cursor_flash"):
        code.extend([base, base+"_verify"])
    return dict(spec_sha256=memory.digest(SPEC), source_sha256=patch.SOURCE,
                code={k: memory.digest(Path(__file__).with_name(k+".py")) for k in code},
                numpy=np.__version__, zlib=zlib.ZLIB_RUNTIME_VERSION)


def histories(frames, width):
    return patch.windows(flash.illuminate(frames, width)).reshape(-1, 64, 64, 64)


def build(folder, arm, clips):
    path = folder / (arm+".bin")
    start = perf_counter()
    archive = codec.bundle([codec.encode(clip, arm) for clip in clips])
    stop = perf_counter()
    path.write_bytes(archive)
    now = perf_counter()
    row = dict(sha256=memory.digest(path), build=stop-start, write=now-stop)
    memory.write(folder / (arm+".json"), row)


def preflight(out, source):
    info = identity(source)
    frames = memory.read_arrays(source)["frames"]
    info["direct"] = {}
    for label, width in flash.WIDTH.items():
        folder = out / label
        folder.mkdir(parents=True, exist_ok=True)
        build(folder, "Full", histories(frames, width))
        info["direct"][label] = {ext: memory.digest(folder / ("Full."+ext)) for ext in ("json", "bin")}
    memory.write(out / "preflight.json", info)


def check_setup(out, source):
    now = identity(source)
    pre = json.loads((out / "preflight.json").read_text())
    require(all(pre[k] == v for k, v in now.items()), "Changed inputs or code")
    for label in flash.WIDTH:
        for ext in ("json", "bin"):
            require(pre["direct"][label][ext] == memory.digest(out / label / ("Full."+ext)), "Changed Full")
    return now


def admitted(out, source):
    info = check_setup(out, source)
    setup = json.loads((out / "setup.json").read_text())
    require(setup["spec_sha256"] == info["spec_sha256"] and
            setup["preflight_sha256"] == memory.digest(out / "preflight.json"), "Stale setup")
    spec = json.loads(SPEC.read_text())
    checks, _ = memory.lab()
    gates = [checks.Requirement(**g) for part in ("input", "control", "measurement") for g in spec[part]]
    evidence = {(x["metric"], x["group"]): (x["value"], x["count"]) for x in setup["observations"]}
    require(len(gates) == len(evidence) == len(setup["observations"])
            and checks.assess(spec["claim"], gates, evidence)["passed"], "Failed admission")


def questions(row):
    """After encoding, choose independent locations and times from record number alone."""
    rng = np.random.default_rng(5040000+row)
    probes = [(p//256, (p%256,)) for p in rng.integers(64*256, size=8).tolist()]
    a, b, c, d = (rng.integers(56, size=4)+(4, 7)[row%2]).tolist()
    j = int(rng.integers(2, 14))
    cell = int(rng.integers(36))
    top = 66+32*(cell//6)+2*(cell%6)
    return probes + [(a, LAMPS), (b, (j,)), (c, BAR), (d, (top, top+1, top+16, top+17))]


def lookup(data, arm, requests):
    def ask(i, seq):
        answers, counts = zip(*(codec.query(data, arm, i, t, ids) for t, ids in seq), strict=True)
        return answers, counts
    start = perf_counter()
    forward = [ask(i, r) for i, r in enumerate(requests)]
    seconds = perf_counter()-start
    for i, req in enumerate(requests):
        a, c = ask(i, reversed(req))
        require((a[::-1], c[::-1]) == forward[i], "Query order changed an answer or its cost")
    raw = b"".join(b"".join(a) for a, _ in forward)
    return (np.frombuffer(raw, "u1").reshape(len(requests), 784),
            np.asarray([c for _, c in forward], np.int32), seconds)


def timeline(data, n):
    """Ask for lamp and bar at opposite times. Then reverse the entire sequence."""
    result = np.empty((n, 56, 576), np.uint8)
    start = perf_counter()
    for i in range(n):
        origin = (4, 7)[i%2]
        seq = [q for j in range(56) for q in ((j, LAMPS, slice(384)), (55-j, BAR, slice(384, 576)))]
        for j, ids, sl in seq:
            raw, _ = codec.query(data, "Index", i, j+origin, ids)
            result[i, j, sl] = np.frombuffer(raw, "u1")
    elapsed = perf_counter()-start
    for i in range(n):
        for j, ids, sl in reversed(seq):
            raw, _ = codec.query(data, "Index", i, j+(4, 7)[i%2], ids)
            require(result[i, j, sl].tobytes() == raw, "Timeline depends on earlier calls")
    return result, elapsed


def command(pixels):
    lamps = pixels.reshape(-1, 2, 12, 4, 4).swapaxes(2, 3).reshape(-1, 8, 48)
    totals = np.stack([lamps[:, :, x:x+8].sum((1, 2)) for x in range(0, 41, 10)], axis=1)
    require(((totals == totals.max(1, keepdims=True)).sum(1) == 1).all(), "Tied lamp")
    return totals.argmax(1).reshape(pixels.shape[:-1])


def check_late(answers, requests, labels, lit):
    i = np.arange(len(requests))
    t = np.array([[x[0] for x in r[8:]] for r in requests])
    observed = command(answers[:, 128:512])
    np.testing.assert_array_equal(observed, labels[i, t[:, 0], 3])
    for j, sl in enumerate((slice(512, 528), slice(528, 720)), 1):
        np.testing.assert_array_equal((answers[:, sl] == 255).all(1), lit[i, t[:, j]])
    # Only the selected 8x8 board tile is available to this readout.
    tiles = answers[:, 720:].reshape(-1, 2, 2, 4, 4).swapaxes(2, 3).reshape(-1, 8, 8)
    cells = tiles[:, 1:, 1:].reshape(-1, 49)
    first = np.array([r[-1][1][0]-66 for r in requests])
    slot = first//32*6+first%32//2
    cursor, goal, walls = labels[i, t[:, 3], :3].T
    expected = np.where((walls >> slot)&1, 4, (cursor == slot)+2*(goal == slot))
    np.testing.assert_array_equal(cells, templates()[expected])
    return dict(commands=np.bincount(observed, minlength=5).tolist(),
                address_on=int(lit[i, t[:, 1]].sum()), bar_on=int(lit[i, t[:, 2]].sum()),
                cells=np.bincount(expected, minlength=5).tolist())


def scan_stats(scan, target, signals, width):
    actions = command(scan[..., :384]).reshape(memory.N, 2, 2, 56)
    lit = (scan[..., 384:] == 255).all(-1).reshape(actions.shape)
    np.testing.assert_array_equal(actions, np.repeat(target[:, :, None, :, 3], 2, axis=2))
    expected = np.broadcast_to(signals[:, None, None, 8:64], lit.shape)
    np.testing.assert_array_equal(lit, expected)
    result = {}
    for a, name in enumerate(memory.ALIGN):
        hot = lit[:, :, a]
        active = expected[:, :, a]
        both = int(hot[active].reshape(-1, width).all(-1).sum()) if width else 0
        result[name] = dict(commands=hot.size, lit=int(hot[active].sum()), dark=int((~hot[~active]).sum()),
                            intact=both, false=int(hot[~active].sum()))
    return result


def summary(x):
    return dict(count=x.size, mean=float(x.mean()), median=float(np.median(x)),
                p95=float(np.percentile(x, 95)), maximum=int(x.max()))


def parts(clip, length, arm):
    if arm == "Full":
        return dict(route=16, anchor=4096, masks=2016, literals=length-6128)
    if arm == "Zlib":
        return dict(deflate_stream=length)
    x = patch.tiles(clip)
    change = (x[1:] != x[:-1]).any(2)
    k = int(change.any(0).sum())
    body = 3*int(change.sum())+(3 if arm == "Index" else 1)*k
    return dict(directory_or_initials=512, changes_and_headers=body, dictionary=length-512-body)


def trial(folder, arm, truth, target, lights, width, requests):
    stamp = json.loads((folder / (arm+".json")).read_text())
    start = perf_counter()
    data = (folder / (arm+".bin")).read_bytes()
    loaded = perf_counter()
    offsets = codec.bounds(data, N)
    frames = np.stack([codec.decode(codec.record(data, i), arm) for i in range(N)])
    decoded = perf_counter()
    require(np.array_equal(frames, truth), "Lossless round trip failed")
    parts_rows = [parts(x, int(n), arm) for x, n in zip(truth, np.diff(offsets), strict=True)]
    labels = np.concatenate([memory.read_frames(batch) for batch in np.split(frames, 24)])
    del frames
    origins = np.resize([4, 7], N)
    scored = labels[np.arange(N)[:, None], origins[:, None]+np.arange(56)].reshape(memory.N, 2, 2, 56, 4)
    identity = np.broadcast_to(np.arange(16), (memory.N, 2, 2, 16))
    physical = memory.summarize(target, scored, identity)
    require(all(v["complete"] == [memory.N//2]*2 for v in physical.values()), "Game fields changed")
    answers, touched, seconds = lookup(data, arm, requests)
    periods = np.arange(64)+np.resize([4, 1], N)[:, None]
    lit = lights[np.arange(N)[:, None]//4, periods]
    late = check_late(answers, requests, labels, lit)
    elapsed = dict(build=stamp["build"], write=stamp["write"], reload=loaded-start,
                   decode=decoded-loaded, queries=seconds)
    output = dict(fields=labels, answers=answers, touched=touched)
    if arm == "Index":
        output["scan"], elapsed["scan"] = timeline(data, N)
        late["timeline"] = scan_stats(output["scan"], target, lights, width)
    path = folder / (arm+".npz")
    np.savez_compressed(path, **output)
    sizes = np.diff(offsets)
    rec = dict(file_bytes=len(data), payload=dict(minimum=int(sizes.min()), mean=float(sizes.mean()),
               maximum=int(sizes.max())), component_bytes={k:sum(r[k] for r in parts_rows) for k in parts_rows[0]},
               directory_bytes=4*(N+1), peak_record=int((sizes+4+4*(np.arange(N) == 0)).max()),
               sha256=stamp["sha256"], audit_sha256=memory.digest(path), seconds=elapsed,
               exact_pixels=truth.size, physical=physical, late=late,
               touch={k:summary(touched[:, sl]) for k, sl in FAMILIES.items()})
    print(arm, rec["payload"], rec["touch"]["all"], elapsed, flush=True)
    return rec, sizes, touched


def compare(sizes, touched):
    charged = sizes["Index"]+4
    charged[0]+=4
    gap = sizes["Full"]-charged
    reads = {}
    for arm in ("Full", "Stream", "Zlib"):
        reads[arm] = {}
        for k, sl in FAMILIES.items():
            delta = touched[arm][:, sl]-touched["Index"][:, sl]
            reads[arm][k] = dict(mean_saved=float(delta.mean()), fewer=int((delta>0).sum()),
                                 equal=int((delta==0).sum()), more=int((delta<0).sum()))
    return dict(smaller=int((gap>0).sum()), minimum_saved=int(gap.min()), reads=reads)


def evaluate(out, source):
    admitted(out, source)
    raw = memory.read_arrays(source)
    target = memory.truth(raw)
    for label, width in flash.WIDTH.items():
        clips = histories(raw["frames"], width)
        for arm in ("Zlib", "Stream", "Index"):
            build(out / label, arm, clips)
        del clips
    # Only now form late requests, from record number alone.
    requests = [questions(i) for i in range(N)]
    results, comparisons = {}, {}
    for label, width in flash.WIDTH.items():
        print(label, flush=True)
        images = histories(raw["frames"], width)
        signals = flash.lights(memory.N, width)
        sizes, counts = {}, {}
        results[label] = {}
        for arm in codec.ARMS:
            rec, sizes[arm], counts[arm] = trial(out/label, arm, images, target, signals, width, requests)
            results[label][arm] = rec
        del images
        comparisons[label] = compare(sizes, counts)
    focus = comparisons["Paired"]
    passed = focus["smaller"] == N and all(v[k]["mean_saved"] > 0 for v in focus["reads"].values()
                                           for k in ("all", "point"))
    # One fixed-stride raw array requires no offset table. The Index point
    # bound comprises two offsets, one address, one count, at most six time
    # probes, one palette number and the literal. Static entries omit search.
    scale = dict(raw_per_record=64**3, raw_point=16, index_static=8+2+16,
                 index_point_bound=8+2+1+6+2+16)
    require(all(arms["Index"]["touch"]["point"]["maximum"] <= scale["index_point_bound"]
                for arms in results.values()), "Exceeded lookup bound")
    report = dict(setup=memory.digest(out / "setup.json"), results=results, comparisons=comparisons, scale=scale,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  decision="success" if passed else "negative")
    memory.write(out / "summary.json", report)
    print("Paired minimum saving", focus["minimum_saved"], report["decision"])


if __name__ == "__main__":
    args = patch.arguments(("preflight", "eval"))
    (preflight if args.mode == "preflight" else evaluate)(args.out, args.source)
