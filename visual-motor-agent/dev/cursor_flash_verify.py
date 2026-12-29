"""Task 00503. Independently check lighting, pixel transport, ranking and physical scores."""
import json

import numpy as np

import cursor_flash as study
import cursor_memory_verify as audit
import cursor_patches_verify as packets
from cursor_check import require
from cursor_memory import digest, read_arrays, read_frames, write

CONDITIONS = ("Clean", "Single", "Paired")
POLICIES = ("Raw", "Median", "Balanced", "Mask", "Random")


def schedule(n, label):
    active = np.zeros((n, 68), bool)
    if label == "Clean":
        return active
    width, room = {"Single": (1, 42), "Paired": (2, 46)}[label]
    rng = np.random.default_rng(50300 + width)
    for row in active:
        cursor = 8
        for t in sorted(rng.choice(room, 8 // width, replace=False)):
            start = t + cursor
            row[start:start+width] = True
            cursor += 1 + width
        on = np.flatnonzero(row)
        lengths = [len(x) for x in np.split(on, np.flatnonzero(np.diff(on) > 1)+1)]
        require(on[0] >= 8 and on[-1] <= 63 and len(on) == 8 and set(lengths) == {width} and
                2 not in np.diff(on), "Flash duration or separation mismatch")
    return active


def overlay(clean, active):
    """Recreate the indicator after cropping, using absolute source-frame coordinates."""
    x = clean.copy()
    strip = x.reshape(len(active), 2, 2, 64, 64, 64)[..., :4, 8:56]
    require(strip.max() < 255 and strip.min() == strip.max(), "Expected an unused margin")
    for i, events in enumerate(active):
        for j, start in enumerate((4, 1)):
            strip[i, :, j, np.flatnonzero(events)-start] = 255
    return x


def check_gate(out, source):
    info = study.check_setup(out, source)
    target, clean = packets.original(source)
    packets.malformed()
    truth = audit.observations(clean)
    evidence = []
    for label in CONDITIONS:
        active = schedule(audit.COUNT, label)
        x = overlay(clean, active)
        read, _ = packets.verify_arm(out / label, "Full", x)
        np.testing.assert_array_equal(read, np.repeat(target[:, :, None], 2, axis=2))
        np.testing.assert_array_equal(truth, audit.observations(x))
        for rows, expected in zip(np.split(x, 24), np.split(truth, 24), strict=True):
            np.testing.assert_array_equal(read_frames(rows), expected)
        obs = audit.prerequisites(target, read)
        for group, n in (("direct pixels", x.size), ("address and size", len(x)), ("corrupted records", 3),
                         ("all physical labels", len(x)*64), ("overlay", len(x))):
            obs.append(dict(metric="errors", group=group, value=0, count=int(n)))
        if label != "Clean":
            flashed = target[:, 0, :, 3][active[:, 8:64]]
            for group, condition in (("event", flashed < 4), ("idle", flashed == 4)):
                obs.append(dict(metric="flashed frames", group=group, count=int(flashed.size),
                                value=int(condition.sum())))
        for r in obs:
            evidence.append(dict(r, group=label + "/" + r["group"]))
        del x
    write(out / "setup.json", dict(spec_sha256=info["spec_sha256"], observations=evidence,
                                    preflight_sha256=digest(out / "preflight.json")))
    for item in evidence:
        print(item["group"], item["value"], item["count"])


def ranking(history, name):
    """Independent median via sorted windows and integer normalization after spatial reduction."""
    if name == "Balanced":
        data = history.reshape(2, 8, 4, 64, 64).astype(float)
        deviations = ((data - data.mean(axis=1, keepdims=True))*8).reshape(16, 4, 64, 64)
        intensity = (deviations**2).sum(axis=1).astype(np.int64)
        cuts = np.arange(0, 64, 4)
        patches = np.add.reduceat(np.add.reduceat(intensity, cuts, axis=1), cuts, axis=2)
        denominator = patches.sum(axis=0)
        denominator[denominator == 0] = 1
        scores = ((patches << 30) // denominator).sum(axis=(1, 2))
        return sorted(range(16), key=lambda i: -scores[i])[:4]
    if name == "Median":
        frames = history.reshape(64, 64, 64)
        triple = np.lib.stride_tricks.sliding_window_view(frames, 3, axis=0)
        filtered = frames.copy()
        filtered[1:-1] = np.sort(triple, axis=3)[..., 1]
        history = filtered
    elif name == "Mask":
        history = history.copy()
        history[..., 0:4, 8:56] = 0
    else:
        require(name == "Raw", "Invalid deterministic selector")
    route = audit.allocation("Adaptive", history.reshape(16, -1))
    return [i for i, slot in enumerate(route) if slot >= 2]


def verify_arm(folder, x, name):
    """Re-read the six-slot records via the coordinate-based parser, using no cached selector data."""
    path = folder / (name + ".bin")
    meta = json.loads((folder / (name + ".json")).read_text())
    size = 24592
    require(meta["record_sha256"] == digest(path) and meta["bytes"] == size and meta["slots"] == 6
            and path.stat().st_size == size*audit.RECORDS, "Unexpected file or budget")
    ix = np.empty((len(x), 16), np.uint8)
    slots = np.empty((len(x), 6, 4, 64, 64), np.uint8)
    rng, sizes = np.random.default_rng(50303), []
    with path.open("rb") as f:
        for j, history in enumerate(x):
            route, bank, used = packets.parse(f.read(size), 6)
            sizes.append(used)
            if name == "Random":
                if j % 4 == 0:
                    draw = np.arange(16)
                    rng.shuffle(draw)
                    kept = draw[:4]
            else:
                kept = ranking(history, name)
            expected = np.array([0]*8 + [1]*8)
            expected[sorted(kept)] = np.arange(2, 6)
            require(np.array_equal(route, expected), f"Bad {name} selection at row {j}")
            for k, stored in enumerate(bank):
                require(np.array_equal(stored, packets.round_mean(history[route == k])), "Filtered content or wrong mean")
            ix[j], slots[j] = route, bank
    require(meta["used_bytes"] == [min(sizes), sum(sizes)/len(sizes), max(sizes)], "Wrong actual byte cost")
    labels = audit.observations(slots)
    t = np.arange(56) + np.resize([4, 7], len(x))[:, None]
    src = (np.arange(len(x))[:, None], np.take_along_axis(ix, t//4, axis=1), t % 4)
    archive = read_arrays(folder / (name + ".npz"))
    readings = labels[src].reshape(audit.COUNT, 2, 2, 56, 4)
    np.testing.assert_array_equal(readings, archive["readings"])
    rows = np.concatenate([np.arange(4*i, 4*i+4) for i in packets.EXAMPLES])
    clips = slots[tuple(part[rows] for part in src)]
    np.testing.assert_array_equal(clips, archive["clips"].reshape(clips.shape))
    white = (slots[..., :4, 8:56].min(axis=(-1, -2)) == 255)[src].reshape(audit.COUNT, 2, 2, 56)
    print("Verified", folder.name, name, "routes, observations, labels and storage", flush=True)
    return readings, ix.reshape(audit.COUNT, 2, 2, 16), white


def selection(target, ids, lit, active):
    """Enumerate the four selected groups individually and check event/flash intersections."""
    result = {}
    for a, label in enumerate(("aligned", "shifted")):
        bins = {"neither": 0, "event_only": 0, "flash_only": 0, "both": 0}
        correct, total = 0, 0
        for i, orders in enumerate(ids):
            flashes = set(np.flatnonzero(active[i]))
            for j, two in enumerate(orders):
                events = set(np.flatnonzero(target[i, j, :, 3] != 4) + 8)
                for k in range(2, 6):
                    start = int(np.flatnonzero(two[a] == k).item())*4 + (4, 1)[a]
                    interval = set(range(start, start+4))
                    event, flash = bool(events & interval), bool(flashes & interval)
                    bins[("neither", "event_only", "flash_only", "both")[event+2*flash]] += 1
                for frame in flashes:
                    total += 1
                    correct += int(lit[i, j, a, frame-8])
        result[label] = dict(bins, flash_restored=[correct, total])
    return result


def decision(results, label, arm):
    harm = False
    challenge, qualified, clean_loss = True, True, False
    for stratum in ("crowded", "spread"):
        clean = results["Clean"][arm][stratum]["complete"][0]
        raw, random, mask, candidate = (results[label][a][stratum]["complete"][0]
                                        for a in ("Raw", "Random", "Mask", arm))
        challenge &= mask-raw >= 29
        clean_loss |= clean <= 136
        harm |= candidate <= max(random, raw) or candidate < 72
        qualified &= candidate >= 137 and min(candidate-random, candidate-raw) >= 29
    if clean_loss or (challenge and harm):
        return "negative"
    return "success" if qualified else "inconclusive"


def verify(out, source):
    study.admitted(out, source)
    report = json.loads((out / "summary.json").read_text())
    require(report["setup"] == digest(out / "setup.json"), "Stale gate")
    target, clean = packets.original(source)
    results, spending = {}, {}
    for label in CONDITIONS:
        folder = out / label
        active = schedule(audit.COUNT, label)
        x = overlay(clean, active)
        direct, identity = packets.verify_arm(folder, "Full", x)
        results[label], spending[label] = {"Full": audit.recount(target, direct, identity)}, {}
        for arm in POLICIES:
            read, route, lit = verify_arm(folder, x, arm)
            if label == "Clean" and arm == "Raw":
                reference = route
                require((read == target[:, :, None]).all(), "Unexpected Clean error")
            if arm == "Mask":
                np.testing.assert_array_equal(route, reference)
                require((read == target[:, :, None]).all(), "Unexpected Mask error")
            results[label][arm] = audit.recount(target, read, route)
            spending[label][arm] = selection(target, route, lit, active)
        del x
    require(report["results"] == results and report["selection"] == spending, "Incorrect counts")
    verdict = {c: {arm: decision(results, c, arm) for arm in ("Median", "Balanced")} for c in CONDITIONS[1:]}
    require(report["descriptive"] == verdict and report["decision"] == verdict["Single"]["Median"],
            "Wrong conclusion")
    write(out / "verified.json", report)
    print("Verified", verdict)


if __name__ == "__main__":
    args = study.patch.arguments(["preflight", "verify"])
    (check_gate if args.mode == "preflight" else verify)(args.out, args.source)
