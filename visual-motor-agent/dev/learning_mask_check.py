"""Task 00216. Audit the stream, clocks and saved states, and count specialization."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import cadence_check as C
from cadence_check import require
import fixed_mask_check as F
import learning_mask as M


def verify_stream(tapes, reference, start, seed, steps):
    """Hash visits in time order independently of interleave() and the training labels."""
    old = C.read(reference / "streams.json")
    sources = []
    for d in C.DOMAINS:
        source = np.load(tapes / "tapes" / f"{d}_s{seed}" / "frames.npy", mmap_mode="r", allow_pickle=False)
        require(source.shape == (500000, 64, 64) and source.dtype == np.uint8, (seed, d))
        require(F.digest(source[:120000]) == old[d]["frames"], "Wrong source prefix")
        sources.append(source)
    if seed == 2:
        sources.reverse()
    lo = 120000 if start == "Warm" else 0
    h = hashlib.sha256()
    for i in range(lo, lo+steps//2, 2000):
        for x in sources:
            h.update(x[i:i+2000])
    return h.hexdigest()


def check_states(path, ref, start, choice, indices, params, label):
    """Recount nonempty groups. Match the initial state and all effective checkpoints."""
    saved = {row["step"]: row for row in map(json.loads, (path / "boundaries.jsonl").read_text().splitlines())}
    base = json.loads((ref / "boundaries.jsonl").read_text().splitlines()[-1 if start == "Warm" else 0])
    for key in ("halves", "forecasts", "updates"):
        require(saved[0][key] == base[key], (path, key, "initial"))
    counts = np.stack([(choice == k).any(axis=1) for k in range(2)], axis=1).cumsum(0)
    steps = len(choice) + 31
    require(list(saved) == list(range(0, steps+1, 2000)), "Missing visit")
    for tick in range(2000, steps+1, 2000):
        row, prev = saved[tick], saved[tick-2000]
        expected = counts[tick-32] + (119969 if start == "Warm" else 0)
        require(row["updates"] == expected.sum(), "Total optimizer steps")
        for i, n in enumerate(expected):
            before, now = prev["halves"][i], row["halves"][i]
            require(now["step"] == n, (path, tick, "step count"))
            if before["step"] == n:
                require(before == now and prev["forecasts"][i] == row["forecasts"][i],
                        (path, tick, "idle state changed"))
            else:
                require(before["weight"] != now["weight"], (path, tick, "no change"))
    for tick in M.checkpoints(start):
        for k, d in enumerate(C.DOMAINS):
            ckpt = path / d / f"ckpt_{tick:08d}.pt"
            model = C.load(ckpt)
            require(model["cfg"] == C.MODEL and model["domain"] == d and model["mask_sha256"] == label, ckpt)
            w = C.vector(model["state"], params, ckpt).numpy()
            require(not w[indices[1-k]].any(), (ckpt, "inactive half present"))
            require(F.digest(w[indices[k]]) == saved[tick]["halves"][k]["weight"], (ckpt, "wrong half"))
    final = C.load(path / "training.pt")
    require(final["mask_sha256"] == label and final["routed"] and final["updates"] == saved[steps]["updates"],
            (path, "terminal checkpoint"))
    packed = C.vector(final["state"], params, path).numpy()
    for idx, state, opt in zip(indices, saved[steps]["halves"], final["optimizers"], strict=True):
        require(F.digest(packed[idx]) == state["weight"], (path, "terminal weights"))
        if state["step"]:
            F.check_optimizer(opt, len(idx), state)
        else:
            require(not opt["state"] and state["exp_avg"] is None and state["exp_avg_sq"] is None,
                    (path, "unused path acquired optimizer state"))
    return counts[-1].tolist()


def rates(choice, world, pure):
    rows = []
    for d in (0, 1):
        for subset in (slice(0, 1), slice(1, None)):
            values = choice[:, subset][(pure & (world == d))[:, subset]]
            require(len(values) > 0, "Missing pure examples")
            rows.append(dict(n=len(values), a=int((values == 0).sum())))
    return rows


def decision(start, choice, world, pure):
    """One mapping for both domains and both kinds of example within a seed."""
    rows = rates(choice, world, pure)
    def shares(first):
        return [Fraction(r["a"] if j//2 == first else r["n"]-r["a"], r["n"])
                for j, r in enumerate(rows)]
    # For a failed cold run, report the better minimum, ties to the original order.
    first = int(start == "Cold" and min(shares(1)) > min(shares(0)))
    specialized = min(shares(first)) >= Fraction(95, 100)
    a = int((choice == 0).sum())
    monopoly = 100 * max(a, choice.size-a) >= 99 * choice.size
    return dict(specialized=specialized, monopoly=monopoly, court_path=first,
                last_pure=rows, last_a=a, last_n=choice.size)


def summarize(start, choice, error, origins, world):
    pure = (origins // 2000) == ((origins + 31) // 2000)
    last = slice(-12000, None)
    result = decision(start, choice[last], world[last], pure[last])
    expected = world ^ result["court_path"]
    visits = []
    for j in range(0, len(choice)+31, 2000):
        sel = slice(max(0, j-31), j+2000-31)
        newest = choice[sel, 0]
        clean = pure[sel, 0]
        visits.append(dict(step=j+2000, world=int(world[sel, 0][0]), pure_n=int(clean.sum()),
                           pure_a=int((newest[clean] == 0).sum()), newest_a=int((newest == 0).sum()),
                           replay_a=int((choice[sel, 1:] == 0).sum()), n=choice[sel].size))
    summary = {}
    for where, subset in (("newest", slice(0, 1)), ("replay", slice(1, None))):
        a = choice[:, subset]
        mix = ~pure[:, subset]
        bad = a != expected[:, subset]
        summary[where] = dict(n=a.size, a=int((a == 0).sum()), mixed=int(mix.sum()),
                              mixed_wrong=int((bad & mix).sum()), pure_wrong=int((bad & ~mix).sum()),
                              ties=int((error[:, subset, 0] == error[:, subset, 1]).sum()))
    result.update(visits=visits, pure=rates(choice, world, pure), **summary)
    return result


def check(out, previous, tapes, run, params, mask):
    start, rule, seed = M.spec(run)
    ref, path = previous / f"Routed_s{seed}", out / run
    steps = 24000 if start == "Warm" else 60000
    label, indices = mask
    info = C.read(path / "info.json")
    require(info["stream_sha256"] == verify_stream(tapes, ref, start, seed, steps), "Interleaving mismatch")
    with np.load(path / "events.npz") as data:
        choice, error, origins = (data[k] for k in ("choice", "error", "starts"))
    require(origins.dtype == np.int64 and F.digest(origins) == info["draws_sha256"], "Replay digest")
    np.testing.assert_array_equal(origins, C.replay(seed, steps))
    require(choice.dtype == np.int8 and choice.shape == origins.shape and error.shape == choice.shape+(2,)
            and error.dtype == np.int64 and error.min() >= 0 and error.max() <= 8*64**2*255**2,
            (run, "invalid choices or errors"))
    worlds = np.repeat(np.tile([seed-1, 2-seed], steps//4000), 2000)
    world = worlds[origins + 31]
    np.testing.assert_array_equal(choice, world if rule == "Known" else error[:, :, 1] < error[:, :, 0])
    updates = check_states(path, ref, start, choice, indices, params, label)
    return dict(updates=updates, **summarize(start, choice, error, origins, world))


def audit(out, previous, tapes, run=None):
    params = dict(C.L.Model(C.MODEL).named_parameters())
    mask = F.partition(out, params)
    require((previous / "mask.bin").read_bytes() == (out / "mask.bin").read_bytes(), "Different partition")
    rows = {}
    for name in ([run] if run else M.RUNS):
        r = rows[name] = check(out, previous, tapes, name, params, mask)
        print(name, {k: v for k, v in r.items() if k != "visits"}, flush=True)
    if run is None:
        passes = {s: all(rows[f"{s}Auto_s{i}"]["specialized"] for i in (1, 2)) for s in M.CYCLES}
        (out / "events.json").write_text(json.dumps(dict(runs=rows, specialization=passes),
                                                   allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "tapes"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--run", choices=M.RUNS)
    audit(**vars(parser.parse_args()))
