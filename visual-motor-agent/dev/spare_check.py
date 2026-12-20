"""Task 00220. Check the restored pair, independent spare and each continuation on CPU.

Spans exclude begin and include end, as in recruit_check. Novelty counts and
rates use newest rows. World-specific and familiar counts exclude mixed rows.
Opportunity start and end are inclusive, with the stop row included in end.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch

import cadence_check as C
from cadence_check import require
import fixed_mask_check as F
import joint_long_check as J
import recruit_check as R


RULES = ("Known", "Plain", "Novel")
RUNS = {f"{rule}_s{seed}": (rule, seed) for seed in (1, 2) for rule in ("Base", *RULES)}
SHA = "e76d6996df50804553f1cede2d3afb16e850b4b9f4a191a2a0dcf196e0553657"


def calibration(errors):
    """For n winners, ceil(19*n/20) = n - floor(n/20). Ties belong to A."""
    require(errors.shape == (40000, 2) and errors.dtype == np.int64
            and 0 <= errors.min() <= errors.max() <= 8*4096*255**2, "Calibration pairs")
    a = errors[:, 0] <= errors[:, 1]
    thresholds, wins = [], []
    for sample in (errors[a, 0], errors[~a, 1]):
        n = len(sample)
        require(n > 0, "Empty calibration sample")
        k = n - n//20 - 1
        thresholds.append(int(np.partition(sample, k)[k]))
        wins.append(n)
    return thresholds, wins


def policy(surprise, winner, limit):
    """Find persistently surprising windows, skip starts in cooldown, then bound each burst."""
    action = np.zeros(len(surprise), np.uint8)
    opened = np.zeros(len(surprise), bool)
    if limit < 64:
        return action, opened
    recent = np.convolve(surprise[:limit], np.ones(64, np.int16), "valid")
    candidates = np.flatnonzero((recent >= 48) & surprise[63:limit]) + 63
    i = 0
    while i < len(candidates):
        start = candidates[i]
        opened[start] = True
        until = min(start+100, limit)
        stop = np.flatnonzero(~surprise[start:until] | (winner[start:until] == 2))
        if len(stop):
            until = start + stop[0]
            action[until] = 2 if surprise[until] else 3
        action[start:until] = 1
        i = candidates.searchsorted(start+500)
    return action, opened


def decisions(events, rule, seed, starts, thresholds):
    fields = {"starts", "choice", "error", "action", "opportunity", "surprise"}
    require(set(events) == fields and rule in RULES, "Unexpected events or rule")
    rows = {k: events[k] for k in fields}
    origin, choice, error = (rows[k] for k in ("starts", "choice", "error"))
    require(origin.dtype == np.int64 and np.array_equal(origin, starts), "Replay origins")
    require(choice.dtype == np.int8 and choice.shape == starts.shape, "Choice format")
    require(error.dtype == np.int64 and error.shape == (*choice.shape, 3)
            and 0 <= error.min() <= error.max() <= 8*4096*255**2, "Byte errors")
    mixed = starts//R.BLOCK != (starts+31)//R.BLOCK
    world = R.schedule(seed)[(starts+31)//R.BLOCK]
    raw = error.argmin(-1).astype(np.int8)
    ties = (error == error.min(-1, keepdims=True)).sum(-1) > 1
    surprise = (error[:, 0, :2] > thresholds).all(axis=1)
    expected = world if rule == "Known" else raw.copy()
    if rule == "Novel":
        action, opened = policy(surprise, raw[:, 0], R.OFF-R.BRANCH)
        expected[action == 1, 0] = 2
    else:
        action, opened = np.zeros(len(raw), np.uint8), np.zeros(len(raw), bool)
    for key, value in (("surprise", surprise), ("opportunity", opened), ("action", action),
                       ("choice", expected)):
        require(rows[key].dtype == (np.int8 if key == "choice" else value.dtype)
                and np.array_equal(rows[key], value), ("Wrong", key))
    return dict(world=world, pure=~mixed, raw=raw, actual=choice, action=action,
                surprise=surprise, opportunity=opened, ties=ties)


def novelty(data, begin, end):
    rows = slice(begin-R.BRANCH, end-R.BRANCH)
    world = data["world"][rows, 0]
    pure = data["pure"][rows, 0]
    action = data["action"][rows]
    masks = dict(surprise=data["surprise"][rows], opportunity=data["opportunity"][rows],
                 forced=action == 1, natural_c=data["raw"][rows, 0] == 2,
                 stopped_win=action == 2, stopped_low=action == 3)

    def group(keep):
        n = int(keep.sum())
        counts = {name: int((keep & mask).sum()) for name, mask in masks.items()}
        return dict(n=n, **counts, rates={k: v/n if n else None for k, v in counts.items()})

    return dict(total=group(np.ones_like(pure)), familiar=group(pure & (world < 2)),
                mixed=group(~pure), **{name: group(pure & (world == i)) for i, name in enumerate(R.WORLD)})


def opportunities(data):
    """Describe each actual opportunity, including those with zero forced updates."""
    result = []
    for i in np.flatnonzero(data["opportunity"]):
        start = int(i)
        end = min(start+100, R.OFF-R.BRANCH)
        action = data["action"][start:end]
        n = int((action == 1).sum())
        if n < len(action):
            reason = {2: "natural_c", 3: "lost_surprise"}[action[n]]
        else:
            reason = "limit" if n == 100 else "withdrawal"
        rows = slice(start, start+n)
        worlds = data["world"][rows, 0]
        result.append(dict(start=R.BRANCH+start+1, end=R.BRANCH+start+n+int(n < len(action)),
                           world=R.WORLD[data["world"][start, 0]], pure=bool(data["pure"][start, 0]),
                           stop=reason, n_forced=n, forced=np.bincount(worlds, minlength=3).tolist(),
                           mixed=int((~data["pure"][rows, 0]).sum())))
    return result


def summarize(data, snapshots, rule, seed):
    result = R.summarize(data, snapshots, rule, seed)
    if rule != "Base":
        result["opportunities"] = opportunities(data)
        result["enabled"] = R.span(data, snapshots, R.BRANCH, R.OFF)
        for span in (result["full"], result["lead"], result["enabled"], result["final"], *result["visits"]):
            span["novelty"] = novelty(data, span["begin"], span["end"])
    return result


def check_training(folder, row, params, indices):
    """Match dense A/B and the separately stored C to their own optimizer and weight hashes."""
    trained = C.load(folder / "training.pt")
    require(trained["routed"] is True and trained["mask_sha256"] == SHA
            and trained["updates"] == row["updates"], (folder, "Training counters"))
    dense = C.vector(trained["state"], params, folder).numpy()
    packed = [dense[idx] for idx in indices]
    if len(row["halves"]) == 3:
        spare = trained["spare"]
        require(spare.shape == (len(indices[0]),) and spare.dtype == torch.float32
                and torch.isfinite(spare).all(), (folder, "Spare format"))
        ptr = spare.untyped_storage().data_ptr()
        require(all(t.untyped_storage().data_ptr() != ptr for t in trained["state"].values()),
                (folder, "Shared spare storage"))
        packed.append(spare.numpy())
    for value, half, opt in zip(packed, row["halves"], trained["optimizers"], strict=True):
        require(F.digest(value) == half["weight"], (folder, "Restored weight"))
        if half["step"]:
            F.check_optimizer(opt, len(value), half)
        else:
            require(not opt["state"] and opt["param_groups"] == trained["optimizers"][0]["param_groups"]
                    and half["exp_avg"] is None and half["exp_avg_sq"] is None,
                    (folder, "Unused optimizer"))


def check_paths(folder, snapshots, params, indices):
    end = max(snapshots)
    ticks = (R.BRANCH,) if end == R.BRANCH else R.SAVES
    paths = {(tick, i): folder / domain / f"ckpt_{tick:08d}.pt"
             for tick in ticks for i, domain in enumerate(R.WORLD)}
    require(set(folder.glob("*/ckpt_*.pt")) == set(paths.values()), (folder, "Checkpoint files"))
    for (tick, i), path in paths.items():
        saved = C.load(path)
        require(saved["cfg"] == C.MODEL and saved["domain"] == R.WORLD[i]
                and saved["mask_sha256"] == SHA, (path, "Configuration"))
        vector = C.vector(saved["state"], params, path).numpy()
        keep = int(i == 1)  # A and C both use the first half.
        require(not vector[indices[1-keep]].any(), (path, "Inactive weights"))
        require(F.digest(vector[indices[keep]]) == snapshots[tick]["halves"][i]["weight"],
                (path, "Path weight"))
    check_training(folder, snapshots[end], params, indices)


def source(folder, seed, stream, draws, params, indices):
    """Check the original 240k input history, clocks and AdamW states before using them."""
    info = C.read(folder / "info.json")
    expected = dict(start="Long", rule="Known", seed=seed, first=R.WORLD[seed-1], block=R.BLOCK,
                    mask_sha256=SHA, stream_sha256=stream["stream_sha256"], draws_sha256=F.digest(draws))
    require(all(info[k] == v for k, v in expected.items()) and info["config"]["model"] == C.MODEL,
            (folder, "Source history"))
    with np.load(folder / "events.npz", allow_pickle=False) as z:
        starts, choice, error = (z[k] for k in ("starts", "choice", "error"))
        J.assignments("Known", seed, starts, choice, error)
    require(np.array_equal(starts, draws), (folder, "Changed replay prefix"))
    old = json.loads((folder / "boundaries.jsonl").read_text().splitlines()[-1])
    steps = J.updates(choice)
    require(old["step"] == R.BRANCH and old["updates"] == sum(steps)
            and [h["step"] for h in old["halves"]] == steps, (folder, "Source clocks"))
    check_training(folder, old, params, indices)
    limits, wins = calibration(error[-40000:, 0])
    return old, limits, wins


def restored(row, old, fresh):
    """Compare both recomputed probe hashes with the seed-214 probes saved in vm-00203."""
    blank = dict(step=0, weight=fresh, exp_avg=None, exp_avg_sq=None)
    require(row["step"] == old["step"] and row["elapsed"] == 0 and row["updates"] == old["updates"]
            and row["halves"] == [*old["halves"], blank], "Changed source pair or fresh spare")
    probes = row["forecasts"]
    require(len(probes) == 3 and probes[:2] == old["forecasts"]
            and all(re.fullmatch("[0-9a-f]{64}", h) for h in probes), "Restored probe signatures")


def audit_seed(out, tapes, previous, seed, rules):
    torch.random.default_generator.manual_seed(220000+seed)
    model = C.L.Model(C.MODEL)
    params = dict(model.named_parameters())
    sha, indices = F.partition(out, params)
    require(sha == SHA and (out / "mask.bin").read_bytes() == (previous / "mask.bin").read_bytes(),
            "Changed partition")
    fresh = F.digest(C.vector(model.state_dict(), params, out).numpy()[indices[0]])
    length = R.END if rules else R.BRANCH
    draws = C.replay(seed, length)
    timeline = R.streams(tapes, seed, length)
    old, thresholds, wins = source(previous / f"LongKnown_s{seed}", seed, timeline[R.BRANCH],
                                   draws[:R.BRANCH-31], params, indices)
    result = {}
    for rule in ("Base", *rules):
        name = f"{rule}_s{seed}"
        folder = out / name
        end = R.BRANCH if rule == "Base" else R.END
        info = C.read(folder / "info.json")
        expected = dict(rule=rule, seed=seed, first=R.WORLD[seed-1], views=list(R.WORLD), block=R.BLOCK,
                        begin=R.BRANCH, kind="latent", layout="spare", thresholds=thresholds,
                        mask_sha256=sha, draws_sha256=F.digest(draws[:end-31]),
                        config=dict(model=C.MODEL, online=dict(steps=end, batch=8, watch=1)),
                        **timeline[end])
        for k, v in expected.items():
            require(info.get(k) == v, (folder, k))
        rows = [json.loads(line) for line in (folder / "boundaries.jsonl").read_text().splitlines()]
        if rule == "Base":
            before, = rows
            restored(before, old, fresh)
            require(not (folder / "events.npz").exists(), "Unexpected training events on Base")
            snapshots = {R.BRANCH: before}
            data = dict(world=np.empty((0, 8), int), pure=np.empty((0, 8), bool),
                        actual=np.empty((0, 8), np.int8), action=np.empty(0, np.uint8), raw=None, ties=None)
        else:
            with np.load(folder / "events.npz", allow_pickle=False) as events:
                data = decisions(events, rule, seed, draws[R.BRANCH-31:], thresholds)
            snapshots = R.check_boundaries(rows, data["actual"], before, None)
        check_paths(folder, snapshots, params, indices)
        record = summarize(data, snapshots, rule, seed)
        record.update(thresholds=thresholds, calibration_win_counts=wins)
        result[name] = record
        print(name, "thresholds", thresholds, "clocks", record["full"]["clocks"],
              "opportunities", len(record.get("opportunities", [])),
              "recruited", record.get("recruited"), flush=True)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "tapes", "previous"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--run", choices=RUNS)
    p.add_argument("--control-only", action="store_true")
    args = p.parse_args(argv)
    rules = ("Known",) if args.control_only else RULES
    if args.run:
        rule, seed = RUNS[args.run]
        require(rule == "Base" or rule in rules, "Unexpected control run")
        audit_seed(args.out, args.tapes, args.previous, seed, () if rule == "Base" else (rule,))
        return
    runs = {}
    for seed in (1, 2):
        runs.update(audit_seed(args.out, args.tapes, args.previous, seed, rules))

    def both(key):
        return {rule: all(runs[f"{rule}_s{seed}"][key] for seed in (1, 2)) for rule in rules}

    output = dict(worlds=R.WORLD, groups=list("ABC"), runs=runs,
                  recruitment=both("recruited"), raw_recruitment=both("raw_recruited"))
    path = args.out / ("events_control.json" if args.control_only else "events.json")
    path.write_text(json.dumps(output, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
