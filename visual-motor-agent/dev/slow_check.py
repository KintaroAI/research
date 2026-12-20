"""Task 00228. Audit the matched live runs, slow copies and paired open-recording scores on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np
import torch

import latest_check as L
from latest_check import K, R, SAVES, ENDS, load, read, require


HALF = 7000
UPDATES = 450240
SEEDS = (1, 2)
GROUPS = ("first", "later", "unseen")


def archived(root, name, train_only):
    """Authenticate the vm-00212 evidence used in this reading."""
    entries = (line.split(maxsplit=1) for line in (root / "SHA256RESULT").read_text().splitlines())
    hashes = {root / path: value for value, path in entries}
    directory = root / name
    files = [directory / f"{t}.pt" for t in SAVES]
    files += [directory / f for f in ("optimizers.pt", "starts.npy", "metrics.jsonl", "info.json")]
    if not train_only:
        files += [root / "summary.json", directory / "verify.json"]
        files += [directory / f"forecast_{t}.npz" for t in SAVES]
        for t in ENDS:
            files += [directory / f"routes_{t}.npz", directory / f"movie_{t}.npy"]
            files += [directory / f"shuffle_{t}_{d}.npz" for d in K.DRAWS]
    for path in files:
        with path.open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == hashes[path],
                    (path, "vm-00212 reference hash"))


def identical(a, b, where):
    """Compare nested saved states, including raw tensor bytes and optimizer settings."""
    require(type(a) is type(b), (where, "Types differ"))
    if isinstance(a, torch.Tensor):
        require(a.dtype == b.dtype and a.shape == b.shape
                and torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)),
                (where, "Tensor mismatch"))
    elif isinstance(a, dict):
        require(a.keys() == b.keys(), (where, "Different fields"))
        for key, val in a.items():
            identical(val, b[key], f"{where}/{key}")
    elif isinstance(a, (list, tuple)):
        require(len(a) == len(b), (where, "Length mismatch"))
        for j, (x, y) in enumerate(zip(a, b, strict=True)):
            identical(x, y, f"{where}/{j}")
    else:
        require(a == b, (where, a, b))


def match_live(folder, old):
    new_info, old_info = [read(path / "info.json") for path in (folder, old)]
    for k in ("device", "torch", "cuda"):
        new_info.pop(k)
        old_info.pop(k)
    require(new_info == old_info, (folder, "Different live training configuration"))
    np.testing.assert_array_equal(*(np.load(p / "starts.npy", allow_pickle=False) for p in (folder, old)),
                                  strict=True)
    records = [(p / "metrics.jsonl").read_text().splitlines() for p in (folder, old)]
    for j, (x, y) in enumerate(zip(*records, strict=True), 1):
        new, prior = json.loads(x), json.loads(y)
        for k in ("tick", "updates", "interval", "losses", "choices"):
            require(new[k] == prior[k], (folder, j*1000, k, "Live sequence differs"))
    identical(load(folder / "optimizers.pt"), load(old / "optimizers.pt"), f"{folder}/optimizers.pt")


def offsets(initial):
    require(list(initial) == ["up", "bias", "down", "gate.weight", "gate.bias"], "Parameter order")
    ids = []
    start = 0
    for value in initial.values():
        n = value.numel()
        ids.extend((start, start+n//2, start+n-1))
        start += n
    return ids


def samples(state):
    return np.concatenate([x.numpy().flat[[0, x.numel()//2, -1]] for x in state.values()])


def average(start, trace):
    """Closed-form sum of step contributions, including the surviving initial weight."""
    age = np.arange(len(trace)-1, -1, -1, dtype=np.float64)
    w = np.exp2(-age/HALF) * -math.expm1(-math.log(2)/HALF)
    return start * 2**(-len(trace)/HALF) + w @ trace.astype(np.float64)


def trace_check(folder, slow, old, seed, digest):
    params = K.initial(seed)
    info = read(slow / "info.json")
    expected = dict(seed=seed, half=HALF, updates=UPDATES, indices=offsets(params), base_sha256=digest)
    require(all(info[k] == v for k, v in expected.items())
            and math.isclose(info["alpha"], -math.expm1(-math.log(2)/HALF), abs_tol=1e-16, rel_tol=0),
            (slow, "Half-life, update count or coordinate order"))
    trace = np.load(slow / "trace.npy", allow_pickle=False)
    require(trace.dtype == np.float32 and trace.shape == (UPDATES, 15) and np.isfinite(trace).all(),
            (slow, "Trace dimensions or invalid values"))
    require({f"{t}.pt" for t in SAVES} == {p.name for p in slow.glob("*.pt")}, (slow, "Slow checkpoints"))
    value, pos = samples(params).astype(np.float64), 0
    prior, differences = params, 0
    for t in SAVES:
        live = load(folder / f"{t}.pt")
        identical(live, load(old / f"{t}.pt"), f"{folder}/{t}.pt")
        update = t//500*469
        np.testing.assert_array_equal(samples(live["state"]), trace[update-1], strict=True,
                                      err_msg=f"{slow} step {update} post-update live weights")
        record = load(slow / f"{t}.pt")
        bank = record.pop("state")
        require(record == dict(arm="Slow", seed=seed, tick=t, updates=update, half=HALF, base_sha256=digest),
                (slow, t, "Slow metadata"))
        require(list(bank) == list(params) and all(L.C.finite(bank[k], v) for k, v in params.items()),
                (slow, t, "Slow weights or precision"))
        require(all(not torch.equal(bank[k], prior[k]) and not torch.equal(bank[k], live["state"][k])
                    for k in params), (slow, t, "Unchanged or copied tensor"))
        value = average(value, trace[pos:update])
        got, expected = samples(bank), value.astype(np.float32)
        np.testing.assert_array_max_ulp(got, expected, maxulp=1)
        differences += np.count_nonzero(got != expected)
        pos, prior = update, bank
    require(pos == len(trace), (slow, "Incomplete trace"))
    print(f"{slow.name} 19 live states, metrics and optimizer matched vm-00212. "
          f"Checked 15 coordinates over {pos:,} steps, {differences}/285 slow values differed "
          "after rounding (at most one float32 ULP).", flush=True)


def pair_counts(slow, old, t):
    """Compare same positions in the first block. Later histories need not match."""
    def pair(path):
        with np.load(path / f"routes_{t}.npz", allow_pickle=False) as record:
            return record["ids"][:, :, :, 0, :, :]

    a, b = pair(slow), pair(old)
    require(a.shape == b.shape == (4, 3, 128, 16, 2), (slow, t, "First forecast block"))
    matched = (a == b).all(-1) | (a == b[..., ::-1]).all(-1)
    return int(matched.sum()), matched.size


def rates(path):
    """Recompute individual +16 rates within recordings before forming period statistics."""
    result = {}
    for t in SAVES:
        with np.load(path / f"forecast_{t}.npz", allow_pickle=False) as archive:
            hits = archive["hit"][:, :, :, 1].sum((2, 3))
            total = archive["eligible"][:, :, :, 1].sum((2, 3))
        scores = hits / total
        result[t] = {g: statistics.fmean(scores[:, L.GROUPS[g]].ravel()) for g in GROUPS}
    return result


def comparison(table, slow, old, seed):
    dense = table["runs"][old.name]["dense"]
    replay = table["runs"][old.name]["replay"]["mean"]
    live, averaged = rates(old), rates(slow)
    periods, matches, first = {}, {}, {}
    for name, values in (("Slow", averaged), ("Latest", live)):
        at_switch = values[20000]["first"]
        first[name] = dict(acquisition=at_switch-dense["first"]["accuracy"][1])
        for t in ENDS:
            first[name][str(t)] = statistics.fmean(values[t-j*5000]["first"] for j in range(6))-at_switch
    for t in ENDS:
        count, n = pair_counts(slow, old, t)
        key = str(t)
        matches[key] = count/n
        groups = {}
        for g in GROUPS:
            copy, current = [[values[t-5000*j][g] for j in range(6)] for values in (averaged, live)]
            mean = statistics.fmean(copy)
            groups[g] = dict(slow_sd=statistics.pstdev(copy), live_sd=statistics.pstdev(current),
                             vs_live=mean-statistics.fmean(current), vs_dense=mean-dense[g]["accuracy"][1],
                             vs_replay=mean-replay[g]["accuracy"][1])
        periods[key] = groups
        print(f"{slow.name} {t} first-block matches {count:,}/{n:,}, +16 slow minus live (pp) "
              f"{[round(100*groups[g]['vs_live'], 5) for g in GROUPS]}", flush=True)
    expected = dict(first=first, periods=periods, pair_match=matches)
    L.verify(expected, table["comparison"][str(seed)], f"comparison/{seed}")


def training(out, previous, replay, latest, seed, train_only):
    torch.set_num_threads(1)
    live, slow = out / f"Latest_s{seed}", out / f"Slow_s{seed}"
    old = latest / live.name
    archived(latest, live.name, train_only)
    dense = previous / f"Dense_s{seed}"
    digest = K.reference(previous, dense, train_only)
    L.replay_files(replay, seed, train_only)
    L.training(live, dense, replay / f"Correct_s{seed}", seed, digest)
    match_live(live, old)
    trace_check(live, slow, old, seed, digest)
    return digest


def evaluate(out, folder, dense, replay, seed, digest):
    torch.set_num_threads(1)
    return L.evaluation(out, folder, dense, replay, seed, digest)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "replay", "latest"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--seed", type=int, choices=SEEDS)
    args = p.parse_args(argv)
    seeds = (args.seed,) if args.seed else SEEDS
    with ProcessPoolExecutor(max_workers=2*len(seeds)) as pool:
        jobs = {s: pool.submit(training, args.out, args.previous, args.replay, args.latest, s, args.train_only)
                for s in seeds}
        digests = {s: job.result() for s, job in jobs.items()}
        if args.train_only:
            return
        table, reference = [read(root / "summary.json") for root in (args.out, args.latest)]
        expected = dict(assignments=list(range(6)), recordings=list(R.SEEDS), horizons=list(R.TIMES),
                        saves=list(SAVES), draws=list(K.DRAWS))
        for key, value in expected.items():
            require(table[key] == reference[key] == value, (key, "Scoring schedule"))
        require(table["counts"] == reference["counts"], "Different eligibility counts")
        if not args.seed:
            runs = {f"{arm}_s{s}" for s in seeds for arm in ("Slow", "Latest")}
            require(set(table["runs"]) == runs and set(table["comparison"]) == {"1", "2"}, "Run set")
        jobs = []
        for seed in seeds:
            old = args.latest / f"Latest_s{seed}"
            slow = args.out / f"Slow_s{seed}"
            L.verify(reference["runs"][old.name], table["runs"][old.name], old.name)
            comparison(table, slow, old, seed)
            for folder in (old, slow):
                jobs.append(pool.submit(evaluate, args.out, folder, args.previous / f"Dense_s{seed}",
                                        args.replay, seed, digests[seed]))
        for job in jobs:
            require(job.result() == table["counts"], "Eligibility mismatch")
    n = len(seeds)*2*4*3*128
    print(f"Recounted {n*2*len(SAVES)*3:,} regular and {n*len(ENDS)*len(K.DRAWS)*3:,} shuffled frames "
          "across live and slow runs. Matched references, group scores, turnover, routing, "
          "matched pairs, differences and population standard deviations.")


if __name__ == "__main__":
    main()
