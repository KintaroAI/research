"""Task 00408. Read the open tests, audit the patch forecasts, and pair every scored target."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

import folio_check
from folio_check import require
from patchvote_check import Audit, METHODS, SIZES, TICKS, data, references
import shift_scores
import tencontest_eval
import wm_measures

METRICS = ("A", "food", "poison", "ball", "paddle")
PRIMARY = ("A", "food", "ball")
RECORDINGS = (1001, 3001, 3002, 3003)


def flags(images, targets):
    """Track each separate disc, glyph and eligible court object, including its recording."""
    cells = np.broadcast_to(np.arange(16), (896, 1, 16))
    letters, _ = folio_check.read_pixels(images["A"][:, None], cells)
    # Input pages are age-major with four consecutive groups of 32 boards per age.
    right = (letters[:, 0] == targets["A"]).reshape(7, 4, 32, 16).swapaxes(0, 1).reshape(4, -1)
    result = {"A": (np.ones_like(right), right, np.zeros_like(right))}
    for world, kinds in (("Discs", ("food", "poison")), ("Breakout", ("ball", "paddle"))):
        grouped = {k: [] for k in kinds}
        for subset, objects in zip(np.split(images[world], 4), targets[world], strict=True):
            for obj in objects:
                shift, gain = wm_measures.locate(subset, obj)
                ok, detected = obj["ok"], gain > 0
                close = (shift**2).sum(1) <= 4
                grouped[obj["kind"]].append((ok, ok & detected & close, ok & ~detected))
        for kind, values in grouped.items():
            require(len(values) == (8 if world == "Discs" else 4), "Changed object count")
            result[kind] = tuple(np.stack(rows).reshape(4, -1)
                                 for rows in zip(*values, strict=True))
    return result


def paired(rows, reference):
    """Gains and losses compare identical glyph cells or object instances to Whole."""
    counts = {}
    for k, (ok, hits, missed) in rows.items():
        mask, base, _ = reference[k]
        require(np.array_equal(ok, mask) and not (hits & missed).any()
                and not ((hits | missed | base) & ~ok).any(), "Invalid matched targets")
        counts[k] = dict(gain=int((hits & ~base).sum()), loss=int((base & ~hits).sum()),
                         both=int((hits & base).sum()), neither=int((ok & ~(hits | base)).sum()))
        require(sum(counts[k].values()) == ok.sum(), "Paired denominator mismatch")
    return counts


def group_counts(rows):
    return {k: [dict(n=int(ok.sum()), hits=int(hit.sum()), misses=int(miss.sum()))
                for ok, hit, miss in zip(*values, strict=True)] for k, values in rows.items()}


def score(images, targets, truth):
    """Independently tally the targets and compare with the original vm-00391 reader."""
    rows = flags(images, targets)
    official = tencontest_eval.measure(images, truth)
    for key, (ok, hits, missing) in rows.items():
        count = dict(n=int(ok.sum()), hits=int(hits.sum()))
        if key != "A":
            count["misses"] = int(missing.sum())
        require(count == official["counts"][key], f"Independent {key} count disagrees")
    return rows, official


def usage(choices):
    """Pixel or code-site weights before decoding. Count both global candidates separately."""
    ids = choices["ids"]
    n = len(ids)
    first, second = (np.bincount(col, minlength=10).tolist() for col in ids.T)
    out = {}
    for arm in METHODS:
        if arm in ("Hard", "Coarse", "Latent", "All"):
            ballot = choices["coarse" if arm == "Latent" else arm.lower()].reshape(n, -1)
            a, b = [(ballot == col[:, None]).mean(1) for col in ids.T]
            mixed = (ballot != ballot[:, :1]).any(1)
        else:
            b = dict(Whole=np.zeros(n), Mean=np.full(n, .5),
                     Global=choices["global_weight"].astype(np.float64),
                     Soft=choices["soft"].mean((1, 2), dtype=np.float64))[arm]
            a = 1-b
            mixed = (a > 0) & (b > 0)
        require((a >= 0).all() and (b >= 0).all() and (a+b <= 1).all(), "Invalid weight")
        out[arm] = dict(n=n, first=100*float(a.mean()), second=100*float(b.mean()),
                        other=100*float((1-a-b).mean()), both=int(((a > 0) & (b > 0)).sum()),
                        mixed=int(mixed.sum()), first_ids=first, second_ids=second)
        for field in ("both", "mixed"):
            out[arm][field+"_pct"] = 100*out[arm][field]/n
    return out


def record(rows, whole, observed, official):
    groups = group_counts(rows)
    rates = {k: [100*g["hits"]/g["n"] for g in counts] for k, counts in groups.items()}
    return dict(**official, paired=paired(rows, whole), group_counts=groups, groups=rates,
                usage=observed)


def sum_dicts(items):
    return {k: sum(v[k] for v in items) for k in items[0]}


def combine_usage(items):
    n = sum(v["n"] for v in items)
    out = dict(n=n)
    for field in ("first", "second", "other"):
        out[field] = sum(v[field]*v["n"] for v in items)/n
    for field in ("both", "mixed"):
        out[field] = sum(v[field] for v in items)
        out[field+"_pct"] = 100*out[field]/n
    for field in ("first_ids", "second_ids"):
        out[field] = np.sum([v[field] for v in items], axis=0).tolist()
    return out


def aggregate(rows):
    counts = {k: sum_dicts([q["counts"][k] for q in rows]) for k in METRICS}
    paired_counts = {k: sum_dicts([q["paired"][k] for q in rows]) for k in METRICS}
    records = {k: [sum_dicts([q["group_counts"][k][i] for q in rows])
                   for i in range(4)] for k in METRICS}
    for key, count in counts.items():
        grouped = sum_dicts(records[key])
        require(all(grouped[k] == x for k, x in count.items()), "Recording totals differ")
        require(paired_counts[key]["both"]+paired_counts[key]["gain"] == count["hits"],
                "Incorrect paired count")
    return dict(counts=counts, pct={k: 100*v["hits"]/v["n"] for k, v in counts.items()},
                group_counts=records, paired=paired_counts,
                groups={k: [100*r["hits"]/r["n"] for r in v] for k, v in records.items()},
                usage={w: combine_usage([q["usage"][w] for q in rows]) for w in SIZES})


def contrast(x, y):
    """Differences in percentage points. A zero difference counts as a tie."""
    mean, wins, groups, uneven = {}, {}, {}, {}
    for key in METRICS:
        diff = [a["pct"][key]-b["pct"][key] for a, b in zip(x, y, strict=True)]
        mean[key] = float(np.mean(diff))
        wins[key] = sum(d > 0 for d in diff)
        matrix = np.array([a["groups"][key] for a in x])-np.array([b["groups"][key] for b in y])
        groups[key] = matrix.mean(0).tolist()
        uneven[key] = min(groups[key]) < 0 < max(groups[key])
    passes = [k for k in PRIMARY if mean[k] >= 2 and wins[k] >= 4]
    return dict(mean=mean, wins=wins, groups=groups, uneven=uneven, promising=passes,
                general=bool(passes) and all(mean[k] >= -2 for k in PRIMARY))


def summary(checks):
    ordered = {arm: [checks[t]["arms"][arm] for t in TICKS] for arm in METHODS}
    means = {a: {k: float(np.mean([row["pct"][k] for row in rows])) for k in METRICS}
             for a, rows in ordered.items()}
    totals = {a: aggregate(rows) for a, rows in ordered.items()}
    differences = {a: contrast(rows, ordered["Whole"]) for a, rows in ordered.items()}
    for a in METHODS:
        for key in METRICS:
            require(abs(means[a][key]-totals[a]["pct"][key]) < 1e-10,
                    "Checkpoint means disagree with pooled scores")
    return dict(arms={}, ticks=TICKS, methods=METHODS, recordings=RECORDINGS, checks=checks,
                totals=totals, means=means, vs_whole=differences,
                contrasts={f"{a}-{b}": contrast(ordered[a], ordered[b])
                           for a, b in (("Soft", "Global"), ("Latent", "Coarse"))})


@torch.inference_mode()
def run(out, bank, vision, workers=6):
    require(workers >= 1, "Specify at least one CPU worker")
    torch.use_deterministic_algorithms(True)
    histories, targets = references()
    truth = shift_scores.targets("right")[1]["correct"]
    require(np.array_equal(truth.reshape(-1, 16), targets["A"]), "Wrong rotated letters")
    audit = Audit(bank, vision, histories)
    checks = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for tick in TICKS:
            auto, vectors, bank_images = audit.source.load(tick)
            predictions, exposure = {a: {} for a in METHODS}, {a: {} for a in METHODS}
            for w in SIZES:
                arrays = data(out, tick, w)
                decisions = audit.verify(w, arrays, vectors, bank_images, auto)
                shares = usage(decisions)
                for a in METHODS:
                    predictions[a][w] = arrays[a]
                    exposure[a][w] = shares[a]
                print("Checked every forecast and map", tick, w, flush=True)
            # Initialize the original detector caches once before scoring concurrently.
            original, scores = score(predictions["Whole"], targets, truth)
            require(all(scores[k] == auto[k] for k in scores), "Whole differs from vm-00391 Auto")
            jobs = {a: pool.submit(score, predictions[a], targets, truth) for a in METHODS[1:]}
            arms = {"Whole": record(original, original, exposure["Whole"], scores)}
            for a, job in jobs.items():
                rows, values = job.result()
                arms[a] = record(rows, original, exposure[a], values)
            checks[tick] = dict(tick=tick, arms=arms)
            print("Both score readers agree", tick, flush=True)
    result = summary(checks)
    (out/"summary.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n")
    print("Means", result["means"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "bank", "vision"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    run(**vars(parser.parse_args()))
