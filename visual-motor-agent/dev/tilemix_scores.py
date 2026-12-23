"""Tasks 00412–00413. Score the same open targets in the new runs and archived controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path

import numpy as np

from folio_check import require
import motiontime_scores as S
from patchlearn_eval import wait_file
from patchlearn_scores import LATE, OUTPUTS, TICKS, inspect, means, share, training

CONTROLS = ("Uniform", "Local")
STUDIES = {397: (*CONTROLS, "Shuffled"), 398: (*CONTROLS, "Ratio90", "Ratio100")}


def support(trace, arm):
    """Use actual wins, even for Shuffled. A tie keeps both models eligible at 100/0."""
    wins, ties = trace[:, 2:4], trace[:, 4]
    result = {}
    for j, model in enumerate(("T8", "T10")):
        empty = (wins[:, j] == 0) & (ties == 0)
        skipped = int(empty.sum()) if arm == "Ratio100" else 0
        edges = np.flatnonzero(np.diff(np.r_[False, empty, False].astype(int)))
        longest = int(np.diff(edges.reshape(-1, 2), axis=1).max(initial=0))
        quantiles = np.percentile(100*wins[:, j]/64, [5, 50, 95]).tolist()
        result[model] = dict(skipped=skipped, updates=len(trace)-skipped,
                             no_wins=int((wins[:, j] == 0).sum()), all_losses=int(empty.sum()),
                             longest_all_losses=longest, win_pct_5_50_95=quantiles)
    return result


def arm_summary(world, rows, maps, log):
    """Retain the vm-00396 schema, including target counts by open recording."""
    checks = {t: {k: rows[t][k][0] for k in OUTPUTS} for t in TICKS}
    mean = {k: means([checks[t][k] for t in LATE], S.KINDS[world]) for k in OUTPUTS}
    use = [maps[t] for t in LATE]
    detail = {k: float(np.mean([r[k] for r in use])) for k in
              ("both", "t10_tiles", "t10_whole", "disagreement_mae")}
    for key, field in (("agree", "agreement"), ("agree_whole", "global_agreement")):
        detail[field] = share(sum(r[key] for r in use), sum(r["eligible"] for r in use))
    return dict(checks=checks, mean=mean, maps=maps, usage=detail, training=log)


def contrast(world, rows, left, right):
    """Pair individual targets at each save before combining the six late checks."""
    a, member = left
    b, ref = right
    checks = {t: S.compare(rows[a][t][member], rows[b][t][ref]) for t in TICKS}
    late = [checks[t] for t in LATE]
    paired = {k: S.summed([row["paired"][k] for row in late]) for k in S.KINDS[world]}
    return dict(**S.decision(world, late), checks=checks, paired=paired)


def comparisons(world, rows):
    results = {}
    for arm in rows:
        results[arm] = contrast(world, rows, (arm, "Hard"), (arm, "Whole"))
    for a, b in itertools.permutations(rows, 2):
        by_readout = {k: contrast(world, rows, (a, k), (b, k)) for k in OUTPUTS}
        by_readout["practical"] = contrast(world, rows, (a, "Hard"), (b, "Whole"))
        results[a+"-"+b] = by_readout
    return results


def decide(study, world, changes):
    """The primary test is Hard vs Hard. Only the ratio study adds a practical criterion."""
    if study == 397:
        return {"Local": dict(promising=changes["Local-Shuffled"]["Hard"]["passed"])}
    require(study == 398, "Unknown study")
    primary = S.KINDS[world][0]
    result = {}
    for arm in STUDIES[study][2:]:
        passed = changes[arm+"-Local"]["Hard"]["passed"]
        practical = changes[arm+"-Uniform"]["practical"]["delta"][primary]
        result[arm] = dict(promising=passed, recommend=passed and practical >= 2)
    return result


def source(out, prior, world, arm, name):
    rel = f"{world}/{arm}/{name}"
    if arm in CONTROLS:
        from tilemix import verify_prior
        return verify_prior(prior, rel)
    target = out/rel
    wait_file(target)
    return target


def score_world(out, prior, study, world, frozen, pool):
    truth = S.prepare(world)[0][:, 7]
    summary, records = {}, {}
    start = None
    for arm in STUDIES[study]:
        jobs, maps = {}, {}
        for tick in TICKS:
            path = source(out, prior, world, arm, f"forecast_{tick}.npz")
            with np.load(path, allow_pickle=False) as archive:
                data = dict(archive)
            maps[tick] = inspect(data, truth)
            if tick == 0:
                if start is None:
                    start = data
                require(data.keys() == start.keys(), "Changed forecast fields")
                for k in start:
                    np.testing.assert_array_equal(data[k], start[k], strict=True, err_msg="Wrong initial "+k)
            jobs[tick] = {k: pool.submit(S.score_image, world, data[k]) for k in OUTPUTS}
        trace = source(out, prior, world, arm, "training.npy")
        log = training(trace)
        rows = records[arm] = {}
        for tick in TICKS:
            rows[tick] = {k: job.result() for k, job in jobs[tick].items()}
            print(world, arm, tick, "verified", rows[tick]["Hard"][0]["pct"], flush=True)
        info = summary[arm] = arm_summary(world, rows, maps, log)
        if arm in CONTROLS:
            require(json.loads(json.dumps(info, allow_nan=False)) == frozen[arm],
                    f"Recomputed {world} {arm} disagrees with vm-00396")
        info["support"] = support(np.load(trace, allow_pickle=False), arm)
    changes = comparisons(world, records)
    summary["comparisons"] = changes
    summary["decision"] = decide(study, world, changes)
    print(world, summary["decision"], flush=True)
    return summary


def run(out, prior, study):
    from tilemix import verify_prior

    frozen = json.loads(verify_prior(prior, "summary.json").read_text())
    require(frozen["ticks"] == list(TICKS) and frozen["late"] == list(LATE)
            and frozen["recordings"] == list(S.RECORDINGS), "Unexpected control schedule")
    with ThreadPoolExecutor(max_workers=8) as pool:
        worlds = {w: score_world(out, prior, study, w, frozen["worlds"][w], pool) for w in S.KINDS}
    summary = dict(arms={}, study=study, methods=STUDIES[study], ticks=TICKS,
                   late=LATE, recordings=S.RECORDINGS, worlds=worlds)
    (out/"summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--study", required=True, type=int, choices=STUDIES)
    run(**vars(parser.parse_args()))
