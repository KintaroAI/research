"""Task 00216. Independently recount routing, skills and decisions from the archives on CPU.

Read the open vm-00170 eligibility masks and the actual vm-00199 240k
detections. Use integer counts for every threshold, including +16 hits.
"""
import argparse
from fractions import Fraction
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

import auto_mask_recount as A
from auto_mask_recount import DOMAINS, PARTITION, SEEDS
import cadence_recount as R
from cadence_recount import EXAMS, KINDS, TICKS, require, same


STEPS = {"Warm": (14000, 16000, 18000, 20000, 22000, 24000),
         "Cold": (38000, 40000, 46000, 48000, 58000, 60000)}
RULES = ("Auto", "Known")
RUNS = {f"{start}{rule}_s{seed}": (start, rule, seed)
        for start, rule, seed in product(STEPS, RULES, SEEDS)}


def assignments(choice, error, rule, world, path):
    require(choice.shape == world.shape and choice.dtype == np.int8, (path, "choice"))
    require(error.shape == (*choice.shape, 2) and error.dtype == np.int64, (path, "error"))
    require(error.min() >= 0 and error.max() <= 8 * 4096 * 255**2, (path, "squared errors"))
    # Only the Known control is given a world label. The energy interventions
    # affect learning alone, even when the forecast is taken before withdrawal.
    expected = world if rule == "Known" else error[..., 1] < error[..., 0]
    np.testing.assert_array_equal(choice, expected, err_msg=f"Wrong assignment at {path}")


def specialization(choice, world, pure, start):
    """One permutation per seed has to work in all four pure groups."""
    counts = []
    for columns, d in product((slice(0, 1), slice(1, 8)), (0, 1)):
        use = pure[:, columns] & (world[:, columns] == d)
        n = int(use.sum())
        require(n > 0, "Missing pure examples")
        matched = np.count_nonzero(choice[:, columns][use] == d)
        counts.append((matched, n))
    direct = all(20 * matched >= 19 * n for matched, n in counts)
    swapped = all(20 * matched <= n for matched, n in counts)
    # The monopoly test includes every mixed window too.
    b = int(np.count_nonzero(choice))
    monopoly = 100 * min(b, choice.size - b) <= choice.size
    return direct or (start == "Cold" and swapped), monopoly


def check_counts(run, saved, choice, error, world, pure):
    """Group by the visit of the current tick, including replay from earlier visits."""
    a = choice == 0
    visit = np.arange(31, len(choice)+31) // 2000
    require(len(saved["visits"]) == visit[-1]+1, (run, "visit count"))
    for i, row in enumerate(saved["visits"]):
        rows = visit == i
        group, clean = a[rows], pure[rows, 0]
        expected = dict(step=2000*(i+1), world=world[rows, 0][0], pure_n=clean.sum(),
                        pure_a=(clean & group[:, 0]).sum(), newest_a=group[:, 0].sum(),
                        replay_a=group[:, 1:].sum(), n=group.size)
        require(row == expected, (run, "visit", i+1))
    # Each bin identifies world, newest/replay and path, in that order.
    replay = np.arange(8) > 0
    bins = 4*world + 2*replay + choice
    def counts(key, length):
        table = np.bincount(bins[-length:][pure[-length:]], minlength=8).reshape(4, 2)
        require(saved[key] == [dict(n=x+y, a=x) for x, y in table], (run, key))
        return table

    counts("pure", len(choice))
    last = counts("last_pure", 12000)
    require(saved["last_a"] == a[-12000:].sum() and saved["last_n"] == 12000*8, (run, "last totals"))
    # The reported orientation for a failed Cold run maximizes the worst pure rate.
    correct = [Fraction(int(row[d]), int(row.sum())) for row, d in zip(last, (0, 0, 1, 1))]
    swap = run.startswith("Cold") and max(correct) + min(correct) < 1
    require(saved["court_path"] == int(swap), (run, "court path"))
    wrong = (choice != world) ^ swap
    ties = error[..., 0] == error[..., 1]
    for key, subset in (("newest", ~replay), ("replay", replay)):
        use = a[:, subset]
        expected = dict(n=use.size, a=use.sum(), mixed=(~pure[:, subset]).sum(),
                        mixed_wrong=(wrong & ~pure)[:, subset].sum(), pure_wrong=(wrong & pure)[:, subset].sum(),
                        ties=ties[:, subset].sum())
        require(saved[key] == expected, (run, key))


def events(out):
    report = json.loads((out / "events.json").read_text())
    require(report["runs"].keys() == RUNS.keys(), "Wrong set of training runs")
    passed = {s: True for s in STEPS}
    for run, (start, rule, seed) in RUNS.items():
        path = out / run / "events.npz"
        with np.load(path, allow_pickle=False) as data:
            origins, choice, error = data["starts"], data["choice"], data["error"]
        steps = STEPS[start][-1]
        require(origins.shape == (steps-31, 8) and origins.dtype == np.int64, (path, "starts"))
        np.testing.assert_array_equal(origins[:, 0], np.arange(steps-31))
        require((origins >= 0).all() and (origins <= origins[:, :1]).all(), (path, "noncausal replay"))
        labels = (np.arange(steps) // 2000 + seed - 1) % 2
        world = labels[origins + 31]
        assignments(choice, error, rule, world, path)
        pure = labels[origins] == world
        saved = report["runs"][run]
        if rule == "Auto":
            # Restrict update times, leaving the replayed origins unrestricted.
            specialized, monopoly = specialization(choice[-12000:], world[-12000:], pure[-12000:], start)
            require(saved["specialized"] is specialized, (run, "specialization"))
            require(saved["monopoly"] is monopoly, (run, "monopoly"))
            passed[start] &= specialized
        check_counts(run, saved, choice, error, world, pure)
    require(report["specialization"] == passed, "Wrong specialization decision")
    return passed


def readings(raw, mask, held, domain, path):
    """Count missing detections as failures. Keep the exact per-recording hit fraction."""
    row, hits = R.measure(raw, mask)
    require(held.keys() == set(KINDS[domain]), (path, "objects"))
    for kind in held:
        same(held[kind], row[kind], f"{path} {kind}")
    return row, Fraction(int(hits[KINDS[domain][0]][1]), int(row["n"][1]))


def forecast(path, meta, mask):
    data, marker = A.read(path, meta)
    domain = meta["domain"]
    world = np.full(256, DOMAINS.index(domain))
    choice, error = data.pop("choice"), data.pop("error")
    assignments(choice, error, meta["rule"], world, path)
    fixed = dict(e=R.COPIES, s=R.STARTS, ticks=TICKS, kinds=KINDS[domain])
    fields = {*fixed, "dist", "found", "sq"}
    if domain == "discs":
        fields.update(("cdist", "cfound", "area"))
    raw = {}
    for route in (*DOMAINS, "selected"):
        a = raw[route] = {k: data.pop(f"{route}_{k}") for k in fields}
        for field, value in fixed.items():
            np.testing.assert_array_equal(a[field], value, err_msg=f"{path} {route} {field}")
        if route != "selected":
            R.measure(a, mask)
    require(not data, (path, "extra forecast arrays"))
    # The vm-00200 join check uses the name 'auto' for the selected rows.
    raw["auto"] = raw.pop("selected")
    A.check_join(raw, choice)
    row, rate = readings(raw["auto"], mask, marker["held"], domain, path)
    row["a"] = np.full(3, np.count_nonzero(choice == 0) / 256)
    row["ties"] = np.full(3, np.count_nonzero(error[:, 0] == error[:, 1]) / 256)
    return row, rate


def verify_mean(saved, results, label):
    rows, rates = zip(*results)
    require(saved.keys() == rows[0].keys(), (label, "metric names"))
    for field in saved:
        # An undefined area in any recording propagates to the whole mean.
        same(saved[field], np.mean([r[field] for r in rows], axis=0), f"{label} {field}")
    return sum(rates) / len(rates)


def references(mixed, previous, report):
    frames, masks, old = {}, {}, {}
    require(report.keys() == {"1", "2"}, "Missing vm-00199 seed")
    for name, exam_seed in EXAMS.items():
        frames[name] = []
        for d in DOMAINS:
            common = dict(domain=d, exam=name, seed=exam_seed, starts=256, batch=64)
            masks[d, name], mark = R.reference(mixed, Path("exams") / d / name, common)
            frames[name].append(mark)
    for seed, d in product(SEEDS, DOMAINS):
        records = []
        for name in EXAMS:
            raw, marker = A.original(previous, seed, d, name, frames[name])
            records.append(readings(raw, masks[d, name], marker["held"], d, (seed, d, name)))
        old[seed, d] = verify_mean(report[str(seed)][d], records, f"vm-00199 {seed} {d}")
    return frames, masks, old


def checkpoint(out, frames, masks, run, spec, step):
    """Authenticate one forecast set against both checkpoint files and the open recordings."""
    start, rule, seed = spec
    last = DOMAINS[(step // 2000 + seed) % 2]
    weights = [hashlib.sha256((out / run / d / f"ckpt_{step:08d}.pt").read_bytes()).hexdigest()
               for d in DOMAINS]
    records = {d: [] for d in DOMAINS}
    for j, d in enumerate(DOMAINS):
        for name, exam_seed in EXAMS.items():
            path = out / "exams" / d / name / f"{run}_{step}"
            meta = dict(run=run, start=start, rule=rule, training_seed=seed, step=step,
                        cycle=((step + 3999) // 4000) * 4000, last=last, domain=d, exam=name,
                        seed=exam_seed, frames=frames[name][j], mask_sha256=PARTITION,
                        routes=list(DOMAINS), weights=weights, starts=256, context=24, recent=8,
                        batch=64, select_batch=128, ticks=list(TICKS))
            records[d].append(forecast(path, meta, masks[d, name]))
    return last, records


def scores(out, frames, masks, report, runs=RUNS, steps=STEPS):
    rates = {}
    require(report["scores"].keys() == report["phases"].keys() == runs.keys(), "Wrong forecast runs")
    for run, (start, rule, seed) in runs.items():
        saved = report["scores"][run]
        require(saved.keys() == set(map(str, steps[start])), (run, "checkpoints"))
        require(report["phases"][run].keys() == set(DOMAINS), (run, "last worlds"))
        for data in (*saved.values(), *report["phases"][run].values()):
            require(data.keys() == set(DOMAINS), (run, "domains"))
        groups = {(d, last): [] for d, last in product(DOMAINS, repeat=2)}
        for step in steps[start]:
            last, by_world = checkpoint(out, frames, masks, run, runs[run], step)
            for d, records in by_world.items():
                verify_mean(saved[str(step)][d], records, f"{run} {step} {d}")
                groups[d, last].extend(records)
        for (d, last), records in groups.items():
            require(len(records) == 12, (run, last, d, "recording count"))
            rates[start, rule, seed, last, d] = verify_mean(report["phases"][run][last][d], records,
                                                           f"{run} after {last} {d}")
    return rates


def verify_skill(row, auto, known, old):
    """Check one phase with exact hit fractions and the predeclared inclusive cutoffs."""
    start, seed, d = row["start"], row["seed"], row["domain"]
    key = start, row.get("rule", "Auto"), seed, row["last"], d
    values = dict(auto=auto, known=known, delta=auto-known)
    if start == "Warm":
        prior = old[seed, d]
        passed = 100 * (max(prior, known) - auto) <= 3
        values.update(previous=prior, vs_previous=auto-prior, floor=None)
    else:
        floor = Fraction(20 if d == "court" else 10, 100)
        passed = 100 * (known - auto) <= 3 and auto >= floor
        values.update(previous=None, vs_previous=None, floor=floor)
    for field, expected in values.items():
        if expected is None:
            require(row[field] is None, (key, field))
        else:
            same(row[field], expected, f"{key} {field}")
    require(row["passed"] is passed, (key, "wrong skill decision"))
    return passed


def decisions(report, rates, old):
    rows = A.by_key(report["decisions"], "start", "seed", "last", "domain")
    skill = {s: True for s in STEPS}
    for key in product(STEPS, SEEDS, DOMAINS, DOMAINS):
        start, seed, last, d = key
        auto, known = [rates[start, rule, seed, last, d] for rule in RULES]
        skill[start] &= verify_skill(rows.pop(key), auto, known, old)
    require(not rows and report["skill"] == skill, "Wrong overall skill decision")
    return skill


def recount(out, mixed, previous):
    specialized = events(out)
    report = json.loads((out / "skills.json").read_text())
    require(report["ticks"] == list(TICKS), "Wrong horizons")
    frames, masks, old = references(mixed, previous, report["previous"])
    rates = scores(out, frames, masks, report)
    skill = decisions(report, rates, old)
    print("Recounted 8 training runs, 384 forecasts, 16 vm-00199 references and 16 skill decisions.")
    for start in STEPS:
        print(f"{start} specialization={specialized[start]} skill={skill[start]} "
              f"qualifies={specialized[start] and skill[start]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "mixed", "previous"):
        parser.add_argument("--" + arg, type=Path, required=True)
    recount(**vars(parser.parse_args()))
