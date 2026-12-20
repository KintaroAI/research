"""Task 00219. Reconstruct schedules, routing and optimizer clocks on CPU.

No training or selector code is used. The archived byte errors supply the raw
votes. The separate model parity test checks the error computation itself.
All spans in events.json exclude begin and include end. Count matrices index
world then recipient, in court/discs/orbit and A/B/C order. Ratios are 0–1.
"""
import argparse
from fractions import Fraction
import hashlib
from itertools import permutations
import json
from pathlib import Path
import re

import numpy as np
import torch

import cadence_check as C
from cadence_check import require
from fixed_mask_check import check_optimizer, digest


WORLD = ("court", "discs", "orbit")
RULES = ("Plain", "Hunger", "Known")
RUNS = {f"{rule}_s{seed}": (rule, seed)
        for seed in (1, 2) for rule in ("Base", *RULES)}
BRANCH, BLOCK, INTRO, OFF, END = 240000, 2000, 244000, 328000, 340000
SAVES = (244000, 246000, 262000, 292000, 316000, 328000, 334000, 340000)


def partition(out, params):
    size = sum(p.numel() for p in params.values())
    ids = np.fromfile(out / "mask.bin", dtype=np.uint8)
    sha = digest(ids)
    require(len(ids) == size == 4113348, "Wrong partition size")
    expected = dict(seed=211, names=list(params), shapes=[list(p.shape) for p in params.values()],
                    total=size, third=size//3, sha256=sha)
    require(C.read(out / "mask.json") == expected, "Partition metadata")
    order = np.random.default_rng(211).permutation(size)
    require(np.array_equal(ids[order], np.repeat(np.arange(3), size//3)), "Wrong partition")
    return sha, [np.flatnonzero(ids == i) for i in range(3)]


def schedule(seed):
    old = (seed-1, 2-seed)
    return np.r_[np.tile(old, 61), np.tile((2, *old), 16)]


def orbit_block(seed, visit):
    """Repaint the four training episodes of a visit from their physical parameters."""
    frames = np.full((BLOCK, 64, 64), 22, np.uint8)
    for j, episode in enumerate(frames.reshape(4, 500, 64, 64)):
        rng = np.random.default_rng([204, 0, seed, 4*visit+j])
        r = rng.uniform(13, 22)
        x, y = rng.uniform(4+r, 59-r, 2)
        phase = rng.uniform(0, 2*np.pi)
        speed = rng.choice([-1, 1]) * rng.uniform(.7, 1.3) / r
        a = phase + np.arange(500)*speed
        for frame, u, v in zip(episode, np.rint(x+r*np.cos(a)).astype(int),
                              np.rint(y+r*np.sin(a)).astype(int), strict=True):
            frame[v-4:v+5, u-4:u+5] = 225
    return frames


def streams(tapes, seed, end):
    """Hash visits in observation order, advancing each world's own time only when present."""
    sources = []
    for world in WORLD[:2]:
        path = tapes / "tapes" / f"{world}_s{seed}"
        frames = np.load(path / "frames.npy", mmap_mode="r", allow_pickle=False)
        require(frames.dtype == np.uint8 and frames.shape == (500000, 64, 64)
                and frames.flags.c_contiguous
                and digest(frames) == C.read(path / "meta.json")["record"]["frames"], path)
        sources.append(frames.reshape(-1, BLOCK, 64, 64))
    history = hashlib.sha256()
    count = [0, 0, 0]
    result = {}
    for tick, w in enumerate(schedule(seed)[:end//BLOCK], start=1):
        block = orbit_block(seed, count[w]) if w == 2 else sources[w][count[w]]
        history.update(block)
        count[w] += 1
        if tick*BLOCK in (BRANCH, END):
            exposure = [n*BLOCK for n in count]
            require(exposure == ([120000, 120000, 0] if tick*BLOCK == BRANCH
                                 else [154000, 154000, 32000]), "Wrong exposure")
            result[tick*BLOCK] = dict(exposure=exposure[:2] if tick*BLOCK == BRANCH else exposure,
                                      stream_sha256=history.hexdigest())
    return result


def guarantees(raw, limit):
    """Use last actual receipt times and an exclusive deadline, independent of the idle counters."""
    expected = raw.copy()
    action = np.zeros(len(raw), np.uint8)
    last = [-1, -1, -1]
    deadline = 0
    for row in range(limit):
        if row >= deadline and row - 1 - min(last) >= 500:
            target = last.index(min(last))
            deadline = row + 100
        if row < deadline:
            if raw[row, 0] == target:
                action[row] = 2
                deadline = row + 1
            else:
                expected[row, 0] = target
                action[row] = 1
        last[expected[row, 0]] = row
    return expected, action


def decisions(events, rule, seed, starts):
    base = rule == "Base"
    fields = {"starts", "choice", "action"} | (set() if base else {"error"})
    require(set(events) == fields, "Event keys")
    origin, choice, action = (events[k] for k in ("starts", "choice", "action"))
    require(origin.dtype == np.int64 and np.array_equal(origin, starts), "Replay origins")
    require(choice.dtype == np.int8 and choice.shape == starts.shape and
            action.dtype == np.uint8 and action.shape == (len(starts),), "Choice or action format")
    last = (starts+31)//BLOCK
    world, pure = schedule(seed)[last], starts//BLOCK == last
    raw = ties = None
    if not base:
        error = events["error"]
        require(error.dtype == np.int64 and error.shape == (*choice.shape, 3)
                and 0 <= error.min() <= error.max() <= 8*64*64*255**2, "Byte errors")
        raw = error.argmin(axis=-1).astype(np.int8)
        ties = (error == error.min(axis=-1, keepdims=True)).sum(axis=-1) > 1
    expected = world if rule in ("Base", "Known") else raw
    actions = np.zeros(len(starts), np.uint8)
    if rule == "Hunger":
        expected, actions = guarantees(raw, OFF-BRANCH)
    require(np.array_equal(action, actions), "Guarantee actions")
    require(np.array_equal(choice, expected), "Wrong assignments")
    return dict(world=world, pure=pure, actual=choice, raw=raw, action=action, ties=ties)


def check_boundaries(rows, choice, before, initial):
    """At every visit check the optimizer clocks and all unchanged groups, including C."""
    begin = BRANCH if before is not None else 0
    end = END if begin else BRANCH
    require(rows[0]["elapsed"] == 0, "Initial time")
    if before is not None:
        require(rows[0] == dict(before, elapsed=0.), "State changed on restoration")
    starts = np.array([h["step"] for h in before["halves"]]) if begin else np.zeros(3, int)
    counts = np.column_stack([(choice == i).any(axis=1).cumsum() for i in range(3)])
    snapshots = {}
    for tick, row in zip(range(begin, end+1, BLOCK), rows, strict=True):
        clocks = starts if tick == begin else starts + counts[tick-max(begin+1, 32)]
        require(row["step"] == tick and row["updates"] == clocks.sum(), (tick, "Update count"))
        require(len(row["forecasts"]) == len(row["halves"]) == 3, (tick, "Missing path"))
        if tick > begin:
            previous = snapshots[tick-BLOCK]
            require(previous["elapsed"] < row["elapsed"] < np.inf, (tick, "Timing"))
        for i, h in enumerate(row["halves"]):
            require(h["step"] == clocks[i], (tick, i, "Clock"))
            hashes = [row["forecasts"][i], h["weight"]]
            moments = [h["exp_avg"], h["exp_avg_sq"]]
            if clocks[i]:
                hashes.extend(moments)
            else:
                require(moments == [None, None], (tick, i, "Unused group has moments"))
            require(all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in hashes),
                    (tick, i, "Missing digest"))
            if tick == 0:
                require(h["weight"] == initial[i], (i, "Wrong initial weights"))
            elif tick > begin:
                old = previous["halves"][i]
                if old["step"] == clocks[i]:
                    require(h == old and previous["forecasts"][i] == row["forecasts"][i],
                            (tick, i, "Idle path changed"))
                else:
                    require(h["weight"] != old["weight"], (tick, i, "No weight change"))
        snapshots[tick] = row
    return snapshots


def weights(folder, snapshots, sha, indices, params):
    end = max(snapshots)
    ticks = (BRANCH,) if end == BRANCH else SAVES
    paths = {(tick, i): folder / name / f"ckpt_{tick:08d}.pt"
             for tick in ticks for i, name in enumerate(WORLD)}
    require(set(folder.glob("*/ckpt_*.pt")) == set(paths.values()), (folder, "Checkpoint files"))
    for (tick, i), path in paths.items():
        saved = C.load(path)
        require(saved["cfg"] == C.MODEL and saved["domain"] == WORLD[i]
                and saved["mask_sha256"] == sha, (path, "Configuration"))
        dense = C.vector(saved["state"], params, path).numpy()
        require(digest(dense[indices[i]]) == snapshots[tick]["halves"][i]["weight"],
                (path, "Packed weights"))
        dense[indices[i]] = 0  # C.vector returns a new CPU tensor.
        require(not dense.any(), (path, "Nonzero inactive coordinates"))
    trained = C.load(folder / "training.pt")
    require(trained["routed"] is True and trained["mask_sha256"] == sha
            and trained["updates"] == snapshots[end]["updates"], (folder, "Training state"))
    dense = C.vector(trained["state"], params, folder).numpy()
    for idx, half, opt in zip(indices, snapshots[end]["halves"], trained["optimizers"], strict=True):
        require(digest(dense[idx]) == half["weight"], (folder, "Final weights"))
        if half["step"]:
            check_optimizer(opt, len(idx), half)
        else:
            require(opt["state"] == {} and opt["param_groups"] == trained["optimizers"][0]["param_groups"],
                    (folder, "Unused optimizer"))


def span(data, snapshots, begin, end):
    """Use a draw's own world, including for replay during another world's visit."""
    first = max(min(snapshots), 31)
    rows = slice(max(begin-first, 0), end-first)
    world, pure, actual, action = (data[k][rows] for k in ("world", "pure", "actual", "action"))

    def counts(routes, mask):
        return np.bincount((3*world + routes)[mask], minlength=9).reshape(3, 3).tolist()

    def votes(routes):
        if routes is None:
            return None
        newest = np.zeros_like(pure)
        newest[:, 0] = True
        return dict(newest=counts(routes[rows], pure & newest),
                    replay=counts(routes[rows], pure & ~newest))

    def totals(mask):
        return dict(newest=int(mask[:, 0].sum()), replay=int(mask[:, 1:].sum()))

    forced = np.zeros_like(pure)
    forced[:, 0] = action == 1
    clocks = [h["step"] for h in snapshots[end]["halves"]]
    steps = [n-h["step"] for n, h in zip(clocks, snapshots[begin]["halves"], strict=True)]
    return dict(begin=begin, end=end, batches=len(action), steps=steps, clocks=clocks,
                actual=votes(data["actual"]), raw=votes(data["raw"]),
                forced=counts(actual, forced), forced_pure=counts(actual, forced & pure),
                stops=int((action == 2).sum()), mixed=totals(~pure),
                ties=None if data["ties"] is None else totals(data["ties"][rows]))


def mappings(votes):
    """Maximize the weakest of the six rates using one permutation for both sources."""
    candidates = []
    for order in permutations(range(3)):
        rates = [Fraction(row[g], sum(row)) for source in ("newest", "replay")
                 for row, g in zip(votes[source], order, strict=True)]
        record = dict(mapping="".join("ABC"[i] for i in order),
                      newest=list(map(float, rates[:3])), replay=list(map(float, rates[3:])),
                      minimum=float(min(rates)))
        record["pass"] = min(rates) >= Fraction(19, 20)
        candidates.append((min(rates), sum(rates), record))
    # Among noncanonical choices only, prefer larger total share then alphabetic order.
    return candidates[0][2], max(candidates[1:], key=lambda row: row[:2])[2]


def summarize(data, snapshots, rule, seed):
    begin, end = min(snapshots), max(snapshots)
    visits = []
    for tick in range(begin, end, BLOCK):
        visit = span(data, snapshots, tick, tick+BLOCK)
        visit["world"] = WORLD[schedule(seed)[tick//BLOCK]]
        visits.append(visit)
    result = dict(rule=rule, seed=seed, visits=visits, full=span(data, snapshots, begin, end))
    if rule == "Base":
        return result
    final = span(data, snapshots, OFF, END)
    official, alternate = mappings(final["actual"])
    raw_official, raw_alternate = mappings(final["raw"])
    first_visit = first_tick = None
    for j, visit in enumerate((v for v in visits if v["world"] == "orbit"), start=1):
        row = visit["raw"]["newest"][2]
        require(sum(row) == BLOCK-31, "Incomplete Orbit visit")
        if first_visit is None and 20*row[2] >= 19*sum(row):
            first_visit, first_tick = j, visit["end"]
    result.update(lead=span(data, snapshots, begin, INTRO), final=final,
                  first_orbit_visit=first_visit, first_orbit_tick=first_tick,
                  official=official, alternate=alternate, raw_official=raw_official,
                  raw_alternate=raw_alternate, recruited=official["pass"],
                  raw_recruited=raw_official["pass"])
    return result


def audit_seed(out, tapes, seed, rules):
    torch.random.default_generator.manual_seed(seed)
    model = C.L.Model(C.MODEL)
    params = dict(model.named_parameters())
    sha, indices = partition(out, params)
    vector = C.vector(model.state_dict(), params, out).numpy()
    initial = [digest(vector[idx]) for idx in indices]
    length = END if rules else BRANCH
    history = streams(tapes, seed, length)
    draws = C.replay(seed, length)
    before = None
    result = {}
    for rule in ("Base", *rules):
        name = f"{rule}_s{seed}"
        folder = out / name
        begin, end = (0, BRANCH) if rule == "Base" else (BRANCH, END)
        starts = draws[:end-31]
        info = C.read(folder / "info.json")
        expected = dict(rule=rule, seed=seed, first=WORLD[seed-1], views=list(WORLD), block=BLOCK,
                        begin=begin, kind="latent", mask_sha256=sha, draws_sha256=digest(starts),
                        config=dict(model=C.MODEL, online=dict(steps=end, batch=8, watch=1)),
                        **history[end])
        for k, v in expected.items():
            require(info.get(k) == v, (name, k))
        with np.load(folder / "events.npz", allow_pickle=False) as events:
            data = decisions(events, rule, seed, starts[max(begin-31, 0):])
        rows = [json.loads(line) for line in (folder / "boundaries.jsonl").read_text().splitlines()]
        snapshots = check_boundaries(rows, data["actual"], before, initial)
        weights(folder, snapshots, sha, indices, params)
        if not begin:
            before = snapshots[BRANCH]
        record = summarize(data, snapshots, rule, seed)
        result[name] = record
        message = f"{name} matched {len(data['actual'])} batches, clocks {record['full']['clocks']}"
        if begin:
            message += (f", recruitment {record['recruited']}, raw {record['raw_recruited']}, "
                        f"first natural C visit {record['first_orbit_visit']}")
        print(message, flush=True)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tapes", type=Path, required=True)
    p.add_argument("--run", choices=RUNS)
    a = p.parse_args(argv)
    if a.run:
        rule, seed = RUNS[a.run]
        audit_seed(a.out, a.tapes, seed, () if rule == "Base" else (rule,))
        return
    runs = {}
    for seed in (1, 2):
        runs.update(audit_seed(a.out, a.tapes, seed, RULES))

    def both(key):
        return {rule: all(runs[f"{rule}_s{seed}"][key] for seed in (1, 2)) for rule in RULES}

    output = dict(worlds=WORLD, groups=list("ABC"), runs=runs,
                  recruitment=both("recruited"), raw_recruitment=both("raw_recruited"))
    (a.out / "events.json").write_text(json.dumps(output, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
