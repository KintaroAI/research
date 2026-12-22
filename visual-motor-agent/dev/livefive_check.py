"""Task 00387. Independent delayed decisions, clocks and live and open outcomes."""
import copy
import hashlib
import json

import numpy as np
import torch

import five_check as F
from folio_check import require
from folio_eval import archive, decode

WORLDS = ("D", "Discs", "A")
READINGS = (0, 500, 1000, 3000, 6000, 12000, 24000, 36000, 48000)
FULL = (0, 500, 24000, 48000)
MOVIES = {
    324: ("5d363c9716f2a59af185fa0a9da6b80045d40dd266a455c7f105f2ca8977e576",
          "d68235039bf75d2977b83c10693d087c6c5e41e3b5afc0d0f315dbbe357c45c0"),
    321: ("44aae58d9bd8e84b58a8c759b9f23c09e5001bb7623a4a578c44803e8b7c390e",
          "32369579a1d828fc03ce62f8fc0b3b705099dadbff5a2e4bcfe6d9c31ed40982"),
}


def movie(prior, seed):
    f, s = MOVIES[seed]
    frames = np.load(prior/"frames.npy")
    require(frames.shape == (48000, 64, 64) and frames.dtype == np.uint8
            and hashlib.sha256(frames).hexdigest() == f, "Unexpected movie")
    require(hashlib.sha256((prior/"stream.npz").read_bytes()).hexdigest() == s, "Incorrect labels")
    with np.load(prior/"stream.npz") as data:
        labels = data["labels"]
    require(labels.shape == (len(frames),) and labels.dtype == np.uint8 and (labels < 3).all(),
            "Bad labels")
    return frames, labels


def decisions(arm, costs, stride, length):
    winners = F.decisions(arm, costs)
    return winners, np.repeat(winners, stride)[:length-31]


def validate(data, length, stride, arm, policy):
    n = 1+(length-32)//stride
    shapes = dict(scores=((n, 5, 2), np.float32), chosen=((n,), np.uint8), active=((n,), np.uint8),
                  writes=((length-31,), np.uint8), losses=((length-31, 2), np.float32))
    require(data.keys() == shapes.keys(), "Incorrect trace fields")
    for key, (shape, dtype) in shapes.items():
        x = data[key]
        require(x.dtype == dtype and x.shape == shape and (x >= 0).all() and np.isfinite(x).all(),
                "Malformed training log")
    best, assigned = policy(arm, data["scores"], stride, length)
    require((best < 5).all() and (assigned <= 5).all(), "Invalid writer")
    np.testing.assert_array_equal(best, data["chosen"], strict=True)
    np.testing.assert_array_equal(assigned, data["writes"], strict=True)
    require(data["active"][0] == 0, "Wrong starting incumbent")
    np.testing.assert_array_equal(data["active"][1:], best[:-1], strict=True)
    expected = np.repeat(best, stride)[:length-31]
    require(((assigned == expected) | (assigned == 5)).all()
            and not data["losses"][assigned == 5].any(), "Updates differ from selected models")


def common(first, second, stride):
    a, c = first, second
    diff = np.flatnonzero(a["writes"] != c["writes"])
    n = int(diff[0]) if len(diff) else len(a["writes"])
    np.testing.assert_array_equal(a["losses"][:n], c["losses"][:n], strict=True)
    # Any forecast made before the first different update has identical
    # parameters at issue time, even when its outcome arrives after that fork.
    due = len(range(24, 32+n, stride))
    np.testing.assert_array_equal(a["scores"][:due], c["scores"][:due], strict=True)
    return n


def states(folder, base, data):
    tokens, snapshots = {}, {}
    last_clock, last_weights = None, None
    moment_set = set()
    for tick in READINGS:
        record = json.loads((folder/f"state_{tick}.json").read_text())
        w, m = record["weights"], record["moments"]
        require(len(w) == 5 and ((tick in FULL and len(m) == 5) or (tick not in FULL and m is None)),
                "Unexpected state layout")
        tokens[tick] = w
        clocks = F.PRIOR + np.bincount(data["writes"][:max(0, tick-31)], minlength=6)[:5]
        np.testing.assert_array_equal(np.array(record["steps"]), clocks, strict=True)
        weights = np.stack([F.content(folder/"weights", k, (F.WIDTH,)) for k in w])
        if tick:
            idle = clocks == last_clock
            np.testing.assert_array_equal(weights[idle], last_weights[idle], strict=True)
        last_clock, last_weights = clocks, weights
        if m is not None:
            moment_set.update(m)
            moments = np.stack([F.content(folder/"moments", k, (2, F.WIDTH)) for k in m])
            require((moments[:, 1] >= 0).all(), "Negative Adam second moment")
            if tick == 0:
                for j in range(5):
                    np.testing.assert_array_equal(weights[j], base["weights"].numpy(), strict=True)
                    np.testing.assert_array_equal(moments[j], base["moments"].numpy(), strict=True)
            if tick <= 500:
                snapshots[tick] = (weights, moments, clocks)
    for sub, names in (("weights", {k for v in tokens.values() for k in v}), ("moments", moment_set)):
        require({p.stem for p in (folder/sub).glob("*.npy")} == names, "Unexpected stored vectors")
    return tokens, snapshots


def letter_hits(answers, truth):
    shape = (len(truth), 1, 16)
    cells = np.broadcast_to(np.arange(16), shape)
    ids, is_clear = decode(truth[:, None], cells)
    require(is_clear.all(), "Unclear source symbols")
    predicted, _ = decode(answers[:, None], cells)
    return dict(cells=int(ids.size), hits=int((ids == predicted).sum()))


def live_outcomes(data, frames, labels, live, stride):
    """Score the actual delivered future, not the expert chosen after seeing it."""
    ends = np.arange(31, len(labels), stride)
    require(live.shape == (len(ends), 8, 64, 64) and live.dtype == np.uint8,
            "Unexpected live pictures")
    changes = np.r_[0, np.cumsum(labels[:-1] != labels[1:])]
    pure = changes[31:] == changes[:-31]
    costs, copy_costs = [], []
    for i in range(0, len(ends), 64):
        ix = ends[i:i+64]
        y = frames[ix[:, None]-np.arange(7, -1, -1)]
        actual = live[i:i+len(ix)]
        for x, output in ((actual, costs), (frames[ix-8, None], copy_costs)):
            error = (x.astype(np.float64)-y)/255
            output.extend(np.square(error).mean((1, 2, 3)))
    costs, copy_costs = map(np.asarray, (costs, copy_costs))
    logged = data["scores"][np.arange(len(ends)), data["active"], 1]
    # Byte conversion introduces at most half an intensity level of error.
    require((abs(np.sqrt(costs)-np.sqrt(logged)) <= 0.5/255+1e-6).all(),
            "Forecast does not match incumbent error")
    switches = data["chosen"][1:] != data["chosen"][:-1]
    same_world = changes[ends][1:] == changes[ends][:-1]
    rows = {}
    for j, w in enumerate(WORLDS):
        selected = pure[ends-31] & (labels[ends] == j)
        require(selected.any(), "No pure live examples")
        tick_mask = pure & (labels[31:] == j)
        item = dict(writes=np.bincount(data["writes"][tick_mask], minlength=6).tolist(),
                    live=int(selected.sum()), mse=float(costs[selected].mean()),
                    copy_mse=float(copy_costs[selected].mean()),
                    served=np.bincount(data["active"][selected], minlength=5).tolist(),
                    switches=int((switches & same_world & (labels[ends[1:]] == j)).sum()))
        if w != "Discs":
            item.update(letter_hits(live[selected, 6], frames[ends[selected]-1]))
        rows[w] = item
    return dict(by_world=rows, mixed=np.bincount(data["writes"][~pure], minlength=6).tolist(),
                switches=int(switches.sum()), within=int((switches & same_world).sum()),
                offers=len(ends), changes=int(changes[-1]),
                updates=np.bincount(data["writes"], minlength=6).tolist())


def summarize(rows, fixed):
    points = {t:rows[str(t)]["Auto"]["pct"] for t in READINGS}
    old = [t for t, p in points.items() if p["A"] < 80 or p["Discs"] < 45]
    good = [t for t, p in points.items() if t not in old and p["joint"] >= 60 and p["D"] >= 80]
    late = [t for t in READINGS if t >= 24000]
    return dict(rows=rows, distinct=fixed, first_pass=next(iter(good), None), old_failures=old,
                late_failures=[t for t in late if t not in good],
                all_three=all(fixed[str(t)]["all_three"] for t in late))


def audit(out, vision, discs, prior, workers, replay, number, *, seed=324, stride=16,
          arms=("Greedy", "Quarter"), policy=decisions):
    import livefive_replay
    require(len(set(arms)) == 2 and stride >= 8, "Invalid study")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    frames, labels = movie(prior, seed)
    base, source = F.A.original(discs, 960000)
    require(base["updates"] == F.PRIOR, "Wrong parent")
    codec, net = F.A.initial(vision, "cuda")
    reader = copy.deepcopy(net)
    inputs, truth = F.cases(codec), F.W.targets()
    reports, devices, logs = {}, {}, []
    for arm in arms:
        folder = out/arm
        info = json.loads((folder/"info.json").read_text())
        expected = dict(arm=arm, source=source, seed=seed, stride=stride, saves=list(READINGS), n=5,
                        base_sha256=F.W.F.SHA256, frames_sha256=MOVIES[seed][0],
                        prior_updates=F.PRIOR, model=codec.cfg, lr=3e-5)
        require(all(info[k] == v for k, v in expected.items()), "Incorrect metadata")
        devices[arm] = info["device"]
        with np.load(folder/"training.npz") as f:
            data = dict(f)
        validate(data, len(frames), stride, arm, policy)
        live = np.load(folder/"live.npy", mmap_mode="r")
        logs.append(data)
        result = live_outcomes(data, frames, labels, live, stride)
        tokens, snapshots = states(folder, base, data)
        count = 0
        if replay:
            count = livefive_replay.verify(codec, net, frames, snapshots[0], snapshots[500],
                                           data, live, stride=stride)
        del snapshots
        print(arm, "verified", count, "updates,", result["switches"], "switches", flush=True)
        cache = F.verify_candidates(folder, tokens, codec, reader, inputs, workers)
        rows, fixed = {}, {}
        for t in READINGS:
            rows[str(t)], fixed[str(t)] = F.reading(folder/f"test_{t}.json", tokens[t], cache, truth)
        result.update(summarize(rows, fixed), forecasts=len(cache), replay_updates=count)
        reports[arm] = result
        print(arm, "old failures", result["old_failures"], "late failures", result["late_failures"],
              "distinct", result["all_three"], flush=True)
    prefix = common(*logs, stride)
    require(len(set(devices.values())) == 1, "Unmatched devices")
    result = dict(experiment=number, arms=reports, seed=seed, stride=stride, devices=devices,
                  common_windows=prefix, end=len(frames), saves=list(READINGS))
    archive(out/"summary.json", result, False)
    return result
