"""Task 00414. Compare the same open questions before and after each world switch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from folio_check import require
import motiontime_scores as S
from patchlearn import ARMS
from patchlearn_eval import wait_file
from patchlearn_scores import OUTPUTS, inspect, means

VISITS = ("Discs", "Breakout")*12
TICKS = tuple(range(0, 48001, 2000))
STEPS = 2000-31


def schedule(world):
    """Index visits by end tick. The final Breakout visit has no subsequent Discs visit."""
    own = [t for w, t in zip(VISITS, TICKS[1:], strict=True) if w == world]
    gaps = [(t, t+2000) for t in own if t < TICKS[-1]]
    require(len(own) == 12 and len(gaps) == (12 if world == "Discs" else 11), "Bad visit order")
    return own, gaps


def training(trace, saves):
    require(trace.shape == (len(VISITS)*STEPS, 5) and np.isfinite(trace).all()
            and (trace >= 0).all() and (trace[:, 2:].sum(1) == 64).all()
            and (trace[:, 2:] == trace[:, 2:].round()).all(), "Invalid training counts")

    def rates(q):
        return dict(zip(("T8", "T10", "tie"), (100*q[:, 2:].mean(0, dtype=float)/64).tolist()))

    visits = []
    previous = 0.
    for i, t in enumerate(TICKS):
        row = saves[str(t)]
        require(row["steps"] == i*STEPS and np.isfinite(row["seconds"])
                and row["seconds"] >= previous, "Invalid training clock")
        if i:
            visits.append(dict(world=VISITS[i-1], tick=t, seconds=row["seconds"]-previous,
                               **rates(trace[(i-1)*STEPS:i*STEPS])))
        previous = row["seconds"]
    return dict(seconds=previous, steps=len(trace), visits=visits, all=rates(trace))


def change(new, old, forgetting=False):
    """Paired repairs and losses always run forward in time. Positive forgetting denotes a loss."""
    diff = S.compare(new, old)
    sign = -1 if forgetting else 1
    for k, pairs in diff["paired"].items():
        # Subtract integer counts first so equal net changes are exact ties.
        diff["delta"][k] = sign*100*(pairs["gain"]-pairs["loss"])/sum(pairs.values())
        diff["groups"][k] = [sign*v for v in diff["groups"][k]]
    return diff


def average(rows):
    kinds = rows[0]["delta"]
    return dict(delta={k: float(np.mean([r["delta"][k] for r in rows])) for k in kinds},
                wins={k: sum(r["delta"][k] > 0 for r in rows) for k in kinds},
                groups={k: np.mean([r["groups"][k] for r in rows], 0).tolist() for k in kinds},
                paired={k: S.summed([r["paired"][k] for r in rows]) for k in kinds})


def timeline(series, own, gaps):
    """Own changes span all 12 visits. Retention requires a completed own-to-other pair."""
    acquire = {t: change(series[t], series[t-2000]) for t in own}
    forget = {b: change(series[b], series[a], True) for a, b in gaps}

    def summarize(checks):
        rows = list(checks.values())
        return dict(checks=checks, all=average(rows), late=average(rows[-6:]))

    return summarize(acquire), summarize(forget)


def levels(series, ticks, kinds):
    rows = [series[t][0] for t in ticks]
    return dict(**means(rows, kinds),
                groups={k: np.mean([r["groups"][k] for r in rows], 0).tolist() for k in kinds})


def reduction(base, local, ends):
    """Uniform loss minus Local loss for each completed interval."""
    require(len(ends) == 6, "Need six complete late gaps")
    kinds = base[ends[0]]["delta"]
    checks = {t: {k: base[t]["delta"][k]-local[t]["delta"][k] for k in kinds} for t in ends}
    groups = {k: np.mean([np.subtract(base[t]["groups"][k], local[t]["groups"][k])
                          for t in ends], 0).tolist() for k in kinds}
    return dict(checks=checks, groups=groups,
                delta={k: float(np.mean([q[k] for q in checks.values()])) for k in kinds},
                wins={k: sum(q[k] > 0 for q in checks.values()) for k in kinds})


def decision(primary, own, other, savings):
    passed = (savings["delta"][primary] >= 2 and savings["wins"][primary] >= 4
              and own["delta"][primary] >= -2 and other["delta"][primary] > 0)
    return dict(passed=passed, absolute=other["delta"][primary] >= 2)


def aggregate(world, records, maps):
    kinds = S.KINDS[world]
    own, gaps = schedule(world)
    starts, ends = zip(*gaps[-6:])
    result = dict(own=own, gaps=gaps, late=gaps[-6:], comparisons={})
    for arm in ARMS:
        rows = records[arm]
        checks = {t: {k: rows[t][k][0] for k in OUTPUTS} for t in TICKS}
        entry = result[arm] = dict(checks=checks, maps=maps[arm], acquisition={}, forgetting={},
                                   peak={}, mean={}, retained={}, all_mean={}, all_retained={})
        for k in OUTPUTS:
            series = {t: rows[t][k] for t in TICKS}
            entry["acquisition"][k], entry["forgetting"][k] = timeline(series, own, gaps)
            peak = entry["peak"][k] = {}
            for kind in kinds:
                tick = max(TICKS, key=lambda t: checks[t][k]["pct"][kind])
                peak[kind] = dict(tick=tick, pct=checks[tick][k]["pct"][kind])
            for field, ticks in (("mean", starts), ("retained", ends),
                                 ("all_mean", [a for a, _ in gaps]),
                                 ("all_retained", [b for _, b in gaps])):
                entry[field][k] = levels(series, ticks, kinds)

    for k in OUTPUTS:
        checks = {t: change(records["Local"][t][k], records["Uniform"][t][k]) for t in TICKS}
        before = average([checks[t] for t in starts])
        after = average([checks[t] for t in ends])
        a, b = [result[arm]["forgetting"][k]["checks"] for arm in ("Uniform", "Local")]
        savings = reduction(a, b, ends)
        for kind in kinds:
            diff = after["delta"][kind]-before["delta"][kind]
            require(abs(diff-savings["delta"][kind]) < 1e-10, "Unmatched retention endpoints")
        result["comparisons"][k] = dict(checks=checks, own=before, retained=after, reduction=savings,
                                        **decision(kinds[0], before, after, savings))
    result["recommend"] = result["comparisons"]["Hard"]["passed"]
    return result


def run(out, workers=8):
    worlds, logs, starts = {}, {}, {}
    reference = {w: S.prepare(w)[0][:, 7] for w in S.KINDS}
    maps = {w: {} for w in S.KINDS}
    records = {w: {} for w in S.KINDS}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for arm in ARMS:
            for w in S.KINDS:
                maps[w][arm], records[w][arm] = {}, {}
            for tick in TICKS:
                for w in S.KINDS:
                    path = out/w/arm/f"forecast_{tick}.npz"
                    wait_file(path)
                    with np.load(path, allow_pickle=False) as f:
                        data = dict(f)
                    maps[w][arm][tick] = inspect(data, reference[w])
                    if tick == 0:
                        hashes = {k: hashlib.sha256(q.tobytes()).hexdigest() for k, q in data.items()}
                        require(starts.setdefault(w, hashes) == hashes, "Unequal initial forecasts")
                    records[w][arm][tick] = {k: pool.submit(S.score_image, w, data[k])
                                             for k in OUTPUTS}
            folder = out/arm
            wait_file(folder/"training.npy")
            wait_file(folder/"info.json")
            info = json.loads((folder/"info.json").read_text())
            logs[arm] = training(np.load(folder/"training.npy", allow_pickle=False), info["saves"])
            for tick in TICKS:
                for w in S.KINDS:
                    rows = records[w][arm][tick]
                    records[w][arm][tick] = {k: job.result() for k, job in rows.items()}
                print(arm, tick, "all maps and open scores checked", flush=True)
    for w in S.KINDS:
        worlds[w] = aggregate(w, records[w], maps[w])
        print(w, "Hard retention", worlds[w]["recommend"], flush=True)
    summary = dict(arms={}, ticks=TICKS, visits=VISITS, recordings=S.RECORDINGS, training=logs,
                   worlds=worlds, general=all(row["recommend"] for row in worlds.values()))
    (out/"summary.json").write_text(json.dumps(summary, allow_nan=False, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    run(**vars(parser.parse_args()))
