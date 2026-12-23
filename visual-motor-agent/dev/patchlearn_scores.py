"""Task 00411. Paired open motion scores and patch preferences of two independent predictors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from folio_check import require
from motiontime import TICKS, updates
import motiontime_scores as S
from patchlearn import ARMS
from patchlearn_eval import wait_file

OUTPUTS = ("T8", "T10", "Whole", "Hard")
LATE = TICKS[-6:]


def share(count, total):
    require(total > 0, "No eligible outcomes")
    return 100*float(count)/total


def inspect(data, truth):
    """Reconstruct maps and outputs, then compare past winners to future +8 tile errors."""
    scores, grid = data["scores"], data["grid"]
    count = len(truth)
    require(scores.shape == (count, 2) and grid.shape == (count, 2, 8, 8)
            and np.isfinite(grid).all() and np.all(grid >= 0), "Wrong observed evidence")
    np.testing.assert_allclose(scores, grid.mean((2, 3)), rtol=2e-6, atol=1e-9)
    whole = np.argmin(scores, 1).astype(bool)
    first, second = grid[:, 0], grid[:, 1]
    hard = np.where(first == second, whole[:, None, None], first > second)
    np.testing.assert_array_equal(data["whole"], whole, strict=True)
    np.testing.assert_array_equal(data["hard"], hard, strict=True)
    x, y = data["T8"], data["T10"]
    tiled = hard[:, np.arange(64)[:, None]//8, np.arange(64)[None, :]//8]
    for k, choice in (("Whole", whole[:, None, None]), ("Hard", tiled)):
        np.testing.assert_array_equal(data[k], np.where(choice, y, x), strict=True)
    # This hindsight diagnostic is computed after all predictions have been made.
    def error(z):
        square = (z.astype(np.int32)-truth)**2
        return square.reshape(count, 8, 8, 8, 8).sum((2, 4))
    a, b = error(x), error(y)
    eligible = (a != b) & (first != second)
    def outcomes(choice):
        return int((eligible & ((b < a) == choice)).sum())
    mixed = hard.any((1, 2)) & ~hard.all((1, 2))
    return dict(t10_whole=100*float(whole.mean()), t10_tiles=100*float(hard.mean()),
                both=100*float(mixed.mean()), eligible=int(eligible.sum()),
                agree=outcomes(hard), agree_whole=outcomes(whole[:, None, None]),
                agreement=share(outcomes(hard), int(eligible.sum())),
                global_agreement=share(outcomes(whole[:, None, None]), int(eligible.sum())),
                disagreement_mae=float(np.abs(x.astype(np.int16)-y).mean()))


def training(path):
    trace = np.load(path, allow_pickle=False)
    require(trace.shape == (updates(TICKS[-1]), 5) and np.isfinite(trace).all()
            and (trace >= 0).all() and (trace[:, 2:].sum(1) == 64).all()
            and (trace[:, 2:] == trace[:, 2:].round()).all(), "Wrong training counts")
    def summarize(q):
        return dict(zip(("T8", "T10", "tie"), (100*q[:, 2:].mean(0, dtype=float)/64).tolist()))
    return dict(all=summarize(trace), first=summarize(trace[:updates(2000)]),
                last=summarize(trace[-updates(2000):]))


def means(rows, kinds):
    counts = {k: S.summed([r["counts"][k] for r in rows]) for k in kinds}
    return dict(counts=counts, pct={k: share(c["hits"], c["n"]) for k, c in counts.items()},
                miss_pct={k: share(c["misses"], c["n"]) for k, c in counts.items()},
                mae=float(np.mean([r["mae"] for r in rows])))


def aggregate(world, records, maps, logs):
    kinds = S.KINDS[world]
    result = {}
    for arm in ARMS:
        rows = records[arm]
        checks = {t: {k: value[0] for k, value in row.items()} for t, row in rows.items()}
        mean = {k: means([checks[t][k] for t in LATE], kinds) for k in OUTPUTS}
        use = [maps[arm][t] for t in LATE]
        detail = {k: float(np.mean([r[k] for r in use])) for k in
                  ("both", "t10_tiles", "t10_whole", "disagreement_mae")}
        for k, field in (("agree", "agreement"), ("agree_whole", "global_agreement")):
            detail[field] = share(sum(r[k] for r in use), sum(r["eligible"] for r in use))
        result[arm] = dict(checks=checks, mean=mean, maps=maps[arm],
                           usage=detail, training=logs[arm])

    def contrast(a, left, b, right):
        delta = {t: S.compare(records[a][t][left], records[b][t][right]) for t in TICKS}
        late = [delta[t] for t in LATE]
        decision = S.decision(world, late)
        return dict(**decision, checks=delta,
                    paired={k: S.summed([d["paired"][k] for d in late]) for k in kinds})

    changes = {k: contrast("Local", k, "Uniform", k) for k in OUTPUTS}
    changes["practical"] = contrast("Local", "Hard", "Uniform", "Whole")
    for arm in ARMS:
        changes[arm] = contrast(arm, "Hard", arm, "Whole")
    primary = kinds[0]
    result["comparisons"] = changes
    result["recommend"] = (changes["Hard"]["passed"]
                           and changes["practical"]["delta"][primary] >= 2)
    return result


def score_world(out, world, pool):
    reference = S.prepare(world)[0][:, 7]
    maps, records, logs = {}, {}, {}
    for arm in ARMS:
        maps[arm], records[arm] = {}, {}
        folder = out/world/arm
        jobs = {}
        for tick in TICKS:
            path = folder/f"forecast_{tick}.npz"
            wait_file(path)
            with np.load(path, allow_pickle=False) as npz:
                data = dict(npz)
            maps[arm][tick] = inspect(data, reference)
            jobs[tick] = {k: pool.submit(S.score_image, world, data[k]) for k in OUTPUTS}
        logs[arm] = training(folder/"training.npy")
        for tick in TICKS:
            records[arm][tick] = {k: job.result() for k, job in jobs[tick].items()}
            print(world, arm, tick, "verified", records[arm][tick]["Hard"][0]["pct"], flush=True)
    for k in OUTPUTS:
        require(records["Uniform"][0][k][0] == records["Local"][0][k][0], "Changed start")
    return aggregate(world, records, maps, logs)


def run(out):
    with ThreadPoolExecutor(max_workers=8) as pool:
        worlds = {world: score_world(out, world, pool) for world in S.KINDS}
    summary = dict(arms={}, ticks=TICKS, late=LATE, recordings=S.RECORDINGS, worlds=worlds)
    (out/"summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
