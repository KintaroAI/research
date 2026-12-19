"""Task 00215. Recount frozen routing and forecast results on CPU without loading a model.

Recreate the visit schedule, read the two past-error sums for every choice,
and join each forecast origin to its recorded choice. Verify both horizons
and objects against the selected path before recounting any decision.
"""
import argparse
import hashlib
import io
from itertools import product
import json
from pathlib import Path

import numpy as np

import cadence_recount as R
from cadence_recount import EXAMS, KINDS, TICKS, require, same
from fixed_mask_recount import PARTITION
import wm_measures as W


SEEDS = (1, 2)
DOMAINS = ("court", "discs")
ARMS = (*DOMAINS, "auto")
OFFSETS = (0, 3, 7, 15, 23, 31, 63)
# Each row is one copy. The first visit differs on odd copies.
WORLD = (np.arange(16)[:, None] + np.arange(32)) % 2


def read(path, expected):
    marker = json.loads(path.with_suffix(".json").read_text())
    packed = path.with_suffix(".npz").read_bytes()
    require(hashlib.sha256(packed).hexdigest() == marker["sha256"], (path, "bad digest"))
    for key, value in expected.items():
        require(marker[key] == value, (path, key))
    with np.load(io.BytesIO(packed), allow_pickle=False) as data:
        return dict(data), marker


def origins(domain, offset):
    """Count local world visits from zero, with the first observation at frame 137."""
    keep = WORLD == DOMAINS.index(domain)
    if offset != 63:
        keep[:, 0] = False
    copy, visit = np.nonzero(keep)
    local = 137 + (visit // 2) * 125 + offset
    stream = visit * 125 + offset
    require(len(copy) == (256 if offset == 63 else 248), "Wrong number of forecast origins")
    return dict(e=copy, s=local, g=stream, kinds=KINDS[domain], ticks=TICKS)


def targets(mixed, name):
    """Use the open recordings, rebuilding the court to check shifted ball visibility."""
    frames, masks = [], {}
    for domain in DOMAINS:
        common = dict(domain=domain, exam=name, seed=EXAMS[name], starts=256, batch=64)
        regular, mark = R.reference(mixed, Path("exams") / domain / name, common)
        frames.append(mark)
        if domain == "court":
            config = Path(__file__).parent / "configs" / "W1_breakout.json"
            exam = W.Exam(json.loads(config.read_text())["env"], seed=EXAMS[name])
            require(hashlib.sha256(exam.frames).hexdigest()[:16] == mark, (name, "court frames"))
        for offset in OFFSETS:
            labels = origins(domain, offset)
            e, s = labels["e"], labels["s"]
            mask = np.ones((len(KINDS[domain]), len(e), len(TICKS)), dtype=bool)
            if domain == "court":
                for i, h in enumerate(TICKS):
                    mask[0, :, i] = exam.things(e, s + h)[0]["ok"]
            if offset == 63:
                np.testing.assert_array_equal(mask, regular)
            masks[domain, offset] = mask
    return frames, masks


def choices(out, seed, name, frames, weights):
    path = out / "choices" / f"s{seed}_{name}"
    expected = dict(seed=seed, step=240000, exam=name, frames=frames, weights=weights,
                    routes=list(DOMAINS), mask_sha256=PARTITION, context=24, recent=8, visit=125,
                    anchor=63, batch=128, tie="court", even_first="court")
    raw, marker = read(path, expected)
    require(raw.keys() == {"choice", "error"}, path)
    chosen, error = raw["choice"], raw["error"]
    require(chosen.dtype == np.int8 and chosen.shape == (16, 4000), (path, "choices"))
    require(error.dtype == np.int64 and error.shape == (16, 4000, 2), (path, "errors"))
    require((chosen[:, :31] == -1).all() and (error[:, :31] == -1).all(), (path, "startup"))
    a, b = np.moveaxis(error[:, 31:], -1, 0)
    require(error[:, 31:].min() >= 0 and error.max() <= 8 * 64**2 * 255**2, (path, "pixel errors"))
    np.testing.assert_array_equal(chosen[:, 31:], b < a, err_msg=f"Wrong routing at {path}")
    correct = chosen.reshape(16, 32, 125) == WORLD[:, :, None]
    totals = dict(seed=seed, name=name, total=16*(4000-31), correct=int(correct.sum()),
                  ties=int((a == b).sum()), initial_total=16*(125-31),
                  initial_correct=int(correct[:, 0].sum()), startup=16*31)
    return chosen, marker["sha256"], totals


def first_and_stats(hits):
    """Nearest ranks, including a missing hit as the sentinel after a visit."""
    first = np.where(hits, np.arange(1, hits.shape[1]+1), 126).min(1)
    ordered = np.sort(first)
    return first, dict(failed=int((first == 126).sum()), **{
        f"p{q}": int(ordered[(q*len(first)-1)//100]) for q in (50, 95)})


def switches(traces, domain):
    """An eight-choice run starting at observation 16 ends at observation 23."""
    d = DOMAINS.index(domain)
    keep = WORLD == d
    keep[:, 0] = False
    visits = [x.reshape(16, 32, 125) for x in traces]
    correct = np.concatenate([v[keep] == d for v in visits])
    require(correct.shape == (992, 125), (domain, "switch count"))
    before = sum(int((v[:, :-1, -1][keep[:, 1:]] == 1-d).sum()) for v in visits)
    settled = correct[:, 31:]
    prefix = np.pad(correct.cumsum(axis=1), ((0, 0), (1, 0)))
    _, first = first_and_stats(correct)
    start, streak = first_and_stats(prefix[:, 8:] - prefix[:, :-8] == 8)
    return dict(n=len(correct), pre_correct=before, total=correct.size, correct=int(correct.sum()),
                correct_by_observation=correct.sum(axis=0).tolist(), first=first, streak=streak,
                settled_correct=int(settled.sum()), settled_total=settled.size,
                by8=int((start <= 8).sum()), by16=int((start <= 16).sum()), by32=int((start <= 32).sum()),
                reversals=int((np.diff(correct.astype(int), axis=1) == -1).sum()),
                wrong_after_streak=int((~correct & (np.arange(125) >= start[:, None]+7)).sum()))


def original(previous, seed, domain, name, frames):
    run = f"Routed_s{seed}"
    path = previous / "exams" / domain / name / f"{run}_Live_240000"
    meta = dict(arm="Routed", run=run, view="Live", training_seed=seed, step=240000, block=2000,
                last=DOMAINS[2-seed], cycle=240000, exposure=120000, route=domain, domain=domain,
                exam=name, seed=EXAMS[name], frames=frames[DOMAINS.index(domain)], starts=256,
                ticks=list(TICKS), batch=64, mask_sha256=PARTITION)
    return R.record(path, meta)


def check_join(group, route):
    """All saved observations for a given start must come from one path."""
    require(np.isin(route, (0, 1)).all(), "Missing selection at forecast origin")
    for i, domain in enumerate(DOMAINS):
        rows = np.flatnonzero(route == i)
        for key in group["auto"].keys() - {"e", "s", "g", "ticks", "kinds"}:
            axis = 0 if key == "sq" else 1
            np.testing.assert_array_equal(group["auto"][key].take(rows, axis=axis),
                                          group[domain][key].take(rows, axis=axis), strict=True,
                                          err_msg=f"Wrong automatic {key} for {domain}")


def forecasts(out, previous, seed, domain, name, offset, chosen, meta, mask, reported):
    labels = origins(domain, offset)
    path = out / "forecasts" / domain / name
    fields = labels.keys() | {"sq", "dist", "found"}
    if domain == "discs":
        fields.update(("cdist", "cfound", "area"))
    raw, hits = {}, {}
    target = KINDS[domain][0]
    for arm in ARMS:
        key = (seed, domain, name, offset, arm)
        record = path / f"s{seed}_{offset}_{arm}"
        expected = dict(meta, domain=domain, offset=offset, starts=len(labels["e"]), arm=arm)
        data, marker = read(record, expected)
        require(data.keys() == fields, (record, "forecast fields"))
        for field, values in labels.items():
            np.testing.assert_array_equal(data[field], values, err_msg=f"{record} {field}")
        row, counts = R.measure(data, mask)
        require(marker["held"].keys() == set(KINDS[domain]), (record, "target names"))
        for kind, value in marker["held"].items():
            same(value, row[kind], str(record))
        summary = reported.pop(key)
        for metric, value in row.items():
            same(summary[metric], value, f"{record} {metric}")
        raw[arm], hits[arm] = data, int(counts[target][1])
    check_join(raw, chosen[labels["e"], labels["g"]])
    if offset == 63:
        prior, old = original(previous, seed, domain, name, meta["frames"])
        require(prior.keys() == fields - {"g"}, "Unexpected vm-00199 fields")
        for field, values in prior.items():
            np.testing.assert_array_equal(raw[domain][field], values, strict=True,
                                          err_msg=f"{path} {field} differs from vm-00199")
        same(old["held"][target], R.measure(prior, mask)[0][target], f"{path} original")
        n = int(mask[np.asarray(KINDS[domain]) == target, :, 1].sum())
        return 100 * (hits[domain] - hits["auto"]) <= 3 * n


def by_key(rows, *fields):
    indexed = {tuple(row[k] for k in fields): row for row in rows}
    require(len(indexed) == len(rows), f"Duplicate results for {fields}")
    return indexed


def recount(out, mixed, previous):
    report = json.loads((out / "decisions.json").read_text())
    timing = by_key(report["switches"], "seed", "domain")
    totals = by_key(report["totals"], "seed", "name")
    scores = by_key(report["forecasts"], "seed", "domain", "name", "offset", "arm")
    require(len(scores) == 336 and len(timing) == 4 and len(totals) == 8, "Unexpected decision row counts")
    for folder, n in (("choices", 8), ("forecasts", 336)):
        for suffix in (".npz", ".json"):
            require(len(list((out / folder).rglob("*" + suffix))) == n, (folder, suffix, "record count"))
    require(hashlib.sha256((previous / "mask.bin").read_bytes()).hexdigest() == PARTITION, "vm-00199 mask")
    refs = {name: targets(mixed, name) for name in EXAMS}
    settled, delays, costs = [], [], []
    for seed in SEEDS:
        root = previous / f"Routed_s{seed}"
        weights = [hashlib.sha256((root / d / "ckpt_00240000.pt").read_bytes()).hexdigest() for d in DOMAINS]
        traces = []
        for name, (frames, masks) in refs.items():
            chosen, digest, total = choices(out, seed, name, frames, weights)
            require(totals.pop((seed, name)) == total, (seed, name, "initial or overall accuracy"))
            traces.append(chosen)
            meta = dict(training_seed=seed, step=240000, exam=name, seed=EXAMS[name], frames=frames,
                        weights=weights, choices_sha256=digest, mask_sha256=PARTITION, ticks=list(TICKS),
                        batch=64, context=24)
            for domain, offset in product(DOMAINS, OFFSETS):
                ok = forecasts(out, previous, seed, domain, name, offset, chosen, meta, masks[domain, offset], scores)
                if offset == 63:
                    costs.append(ok)
        for domain in DOMAINS:
            row = switches(traces, domain)
            saved = timing.pop((seed, domain))
            for field, value in row.items():
                require(saved[field] == value, (seed, domain, field))
            settled.append(100 * row["settled_correct"] >= 99 * row["settled_total"])
            delays.append(100 * row["by16"] >= 95 * row["n"])
    require(not scores and not timing and not totals and len(costs) == 16, "Incomplete recount")
    tests = dict(settled=all(settled), delay=all(delays), forecast=all(costs))
    require(report["criteria"] == tests, "Wrong decision criteria")
    print(f"Verified 508032 choices, 3968 switches, 336 forecasts and 16 vm-00199 references. {tests}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "mixed"):
        p.add_argument("--" + arg, type=Path, required=True)
    recount(**vars(p.parse_args()))
