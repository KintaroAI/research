"""Task 00317. Verify writer margins, prefix parity and retention on the A-first stream."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

import assignment_check as A
import folio_check as F
from folio_check import require
from folio_eval import archive
import spread_check as S
import surprise_check as B
import writer_check as W


ARMS = ("Three", "Quarter", "Half")
MARGINS = {"Quarter": .25, "Half": .5}
SAVES = B.SAVES
REQUIRED = tuple(t for t in SAVES if t >= 264000)
ENDS = B.ENDS[1:]


def metadata(folder, source, cfg):
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm=folder.name, source=source, seed=1, motion_seed=2,
                    visits=list(map(list, B.VISITS)), saves=list(SAVES), model=cfg, lr=3.e-5,
                    base_sha256=F.SHA256, frames_sha256=B.TAPE, prior_updates=900480)
    if folder.name in MARGINS:
        expected["margin"] = MARGINS[folder.name]
    runtime = {k: info.pop(k) for k in ("torch", "cuda", "device")}
    require(info == expected, f"Wrong metadata for {folder.name}")
    return runtime


def trace(folder, hashes):
    chosen, scores, losses = A.trace(folder, 3, hashes)
    require(np.isfinite(scores.sum(-1)).all(), "Nonfinite total cost")
    return dict(chosen=chosen, scores=scores, losses=losses)


def signature(path):
    """Compare exact array bytes independent of ZIP headers and compression."""
    result = {}
    with np.load(path) as f:
        for k in f.files:
            v = np.ascontiguousarray(f[k])
            result[k] = v.shape, v.dtype.str, hashlib.sha256(v).digest()
    return result


def common(a, b):
    """Evidence must agree through the separating decision, updates only up to it."""
    different = np.flatnonzero(a["chosen"] != b["chosen"])
    stop = int(different[0]) if different.size else len(a["chosen"])
    np.testing.assert_array_equal(a["scores"][:stop+1], b["scores"][:stop+1], strict=True)
    np.testing.assert_array_equal(a["losses"][:stop], b["losses"][:stop], strict=True)
    return stop


def prefixes(folders, logs, saves=SAVES):
    cached = {}
    lengths = {k: {} for k in logs}

    def read(path):
        if path not in cached:
            cached[path] = signature(path)
        return cached[path]

    for a, b in combinations(logs, 2):
        n = common(logs[a], logs[b])
        lengths[a][b] = lengths[b][a] = n
        for t in saves:
            if t > 500*n:
                break
            for filename in (f"{t}.npz", f"test_{t}.npz"):
                require(read(folders[a]/filename) == read(folders[b]/filename),
                        f"Prefix mismatch for {a} and {b} at {filename}")
    return lengths


def reading(path, rows, cache, truth):
    """Read all forced forecasts once. A test history never inherits a previous choice."""
    decoded, suffix = {}, {}
    with np.load(path) as f:
        for w, n in zip(S.WORLDS, S.SIZES, strict=True):
            costs, images, sample = (f[w+k] for k in ("_loss", "_pixels", "_sample"))
            require(costs.shape == (3, n, 2) and costs.dtype == np.float32 and (costs >= 0).all()
                    and np.isfinite(costs.sum(-1)).all(), "Invalid read evidence")
            suffix[w] = (costs[:, :, 0]+costs[:, :, 1]).argmin(0).astype(np.uint8)
            np.testing.assert_array_equal(f[w+"_choice"], suffix[w], strict=True)
            shown, h = ([0], 7) if w == "Discs" else ([0, 384], 6)
            require(images.shape == (3, n, 64, 64) and images.dtype == np.uint8
                    and sample.shape == (3, len(shown), 8, 64, 64), "Invalid forecast layout")
            np.testing.assert_array_equal(sample[:, :, h], images[:, shown], strict=True)
            decoded[w] = [W.decode(w, image, cache) for image in images]
    for i, name in enumerate(A.NAMES):
        W.recount(rows[name], {w: np.full_like(ids, i) for w, ids in suffix.items()}, decoded, truth)
    informed = {w: np.full_like(ids, np.argmax([rows[k]["pct"][w] for k in A.NAMES]))
                for w, ids in suffix.items()}
    W.recount(rows["Informed"], informed, decoded, truth)
    W.recount(rows["Auto"], suffix, decoded, truth)


def extract(rows):
    auto = rows["Auto"]
    return dict(auto=auto["pct"], passed=A.joint_scores.passes(auto), choices=auto["choice"],
                informed=rows["Informed"]["pct"], forced=[rows[k]["pct"] for k in A.NAMES])


def readings(folder, cache, truth):
    result = {}
    for t in SAVES:
        path = folder/f"test_{t}.npz"
        rows = json.loads(path.with_suffix(".json").read_text())
        require(set(rows) == {"Auto", "Informed", *A.NAMES}, "Unexpected evaluation rows")
        reading(path, rows, cache, truth)
        result[str(t)] = extract(rows)
    return result


def retention(rows):
    require(set(rows) == set(map(str, SAVES)), "Missing open reading")
    passed = [t for t in SAVES if rows[str(t)]["passed"]]
    failed = [t for t in REQUIRED if t not in passed]

    def worst(times):
        result = {}
        for name in ("A", "D", "joint", "Discs", "poison"):
            pct, tick = min((rows[str(t)]["auto"][name], t) for t in times)
            result[name] = dict(pct=pct, tick=tick)
        return result

    recovered = next((t for t in REQUIRED if t > failed[-1]), None) if failed else None
    return dict(first_pass=passed[0] if passed else None, all_ends=all(t in passed for t in ENDS),
                sustained=not failed, failed=failed, recovered=recovered,
                worst=worst([t for t in SAVES if t > B.ENDS[0]]), worst_required=worst(REQUIRED),
                mean_joint=sum(rows[str(t)]["auto"]["joint"] for t in ENDS)/len(ENDS))


def writers(log):
    chosen = log["chosen"]
    costs = log["scores"].sum(-1).astype(float)
    best = costs.argmin(1)
    offers = np.r_[False, best[1:] != chosen[:-1]]
    changes = np.r_[False, chosen[1:] != chosen[:-1]]
    held = offers & ~changes
    visits, handoffs = [], []
    for (world, _, _), start, end in zip(B.VISITS, B.STARTS, B.ENDS, strict=True):
        i, stop = start//500, end//500
        visits.append(dict(world=world, start=start, end=end,
                           episodes=np.bincount(chosen[i:stop], minlength=3).tolist(),
                           switches=int(changes[i+1:stop].sum()), offers=int(offers[i:stop].sum()),
                           held=int(held[i:stop].sum())))
        if i:
            prev, j = int(chosen[i-1]), int(best[i])
            prior = costs[i, prev]
            delta = 100*(prior-costs[i, j])/prior if prior else 0.
            handoffs.append(dict(world=world, tick=start, previous=prev, best=j, chosen=int(chosen[i]),
                                 costs=costs[i].tolist(), reduction_pct=float(delta)))
    intro = B.ENDS[0]//500
    return dict(visits=visits, handoffs=handoffs, offers=int(offers.sum()), held=int(held.sum()),
                switches=int(changes.sum()), first_D=int(chosen[intro]),
                distinct=bool(chosen[intro] not in chosen[:intro]))


def summarize(log, rows):
    return dict(rows=rows, **writers(log), **retention(rows))


def reference(folder, prior_arm):
    """Compare the verified task 00308 suffix readings, never the alternate key readout."""
    rows = {}
    for t in SAVES:
        path = folder/f"test_{t}.npz"
        scores = json.loads(path.with_suffix(".json").read_text())
        A.verify_reading(path, 3, scores, False)
        row = rows[str(t)] = extract(scores)
        require(all(v == prior_arm["rows"][str(t)][k] for k, v in row.items()),
                f"Changed {folder.name} reading at {t}")
    stats = retention(rows)
    require(all(prior_arm[k] == v for k, v in stats.items() if k != "recovered"),
            f"Wrong prior statistics for {folder.name}")
    return dict(rows=rows, **stats)


def decision(arms, references, lengths):
    result = {}
    for name, row in arms.items():
        gain = row["mean_joint"]-arms["Three"]["mean_joint"]
        versus = {k: row["mean_joint"]-ref["mean_joint"] for k, ref in references.items()}
        result[name] = dict(**row, gain=gain, versus=versus, passes=row["sustained"] and gain >= 10)
    return dict(arms=result, references=references, common_episodes=lengths,
                advance=result["Quarter"]["passes"])


def audit(out, vision, discs, tape, prior):
    hashes, _, episodes = B.stream(tape)
    original, source = A.original(discs, 960000)
    codec, net = A.initial(vision, "cuda")
    folders = {**{a: out/a for a in ARMS}, **{a: prior/a for a in B.ARMS}}
    runtimes = [metadata(folder, source, codec.cfg) for folder in folders.values()]
    require(all(r == runtimes[0] for r in runtimes), "Different training environments")
    logs = {}
    for arm in ARMS:
        folder = folders[arm]
        logs[arm] = trace(folder, hashes)
        B.states(folder, codec, net, original, episodes, logs[arm])
        print(arm, "verified all assignments, clocks, opening updates and saved evidence", flush=True)
    with np.load(prior/"features.npz") as f:
        keys = f["features"]
        held = {w: f[w] for w in S.WORLDS}
    previous = json.loads((prior/"summary.json").read_text())["arms"]
    refs = {}
    for name in B.ARMS:
        logs[name] = B.trace(folders[name], hashes, keys, held, source)
        refs[name] = dict(**reference(folders[name], previous[name]), **writers(logs[name]))
    lengths = prefixes(folders, logs)
    print("Matched every pre-divergence prefix", lengths, flush=True)
    cache, truth, arms = {}, W.targets(), {}
    for arm in ARMS:
        rows = readings(folders[arm], cache, truth)
        row = arms[arm] = summarize(logs[arm], rows)
        print(arm, "mean joint, sustained, switches", row["mean_joint"], row["sustained"],
              row["switches"], flush=True)
    summary = decision(arms, refs, lengths)
    print("Quarter gain and advance", summary["arms"]["Quarter"]["gain"], summary["advance"], flush=True)
    archive(out/"summary.json", summary, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "tape", "prior"):
        p.add_argument("--"+k, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    audit(**vars(p.parse_args()))
