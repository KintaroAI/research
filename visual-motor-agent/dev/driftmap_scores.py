"""Task 00410. Independent registration and transport checks, open scoring and paired counts."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import numpy as np

import cross_data
import cross_discs
import fourth_eval
from driftmap import TICKS, METHODS, WORLDS, HORIZON, verify, read, arguments
from folio_check import require
from patchvote_check import equal, byte
from patchvote_scores import score, paired, group_counts, contrast, METRICS, RECORDINGS
from shift_scores import targets


def motion_check(a, b, step, gain):
    """Recount every allowed match directly with integer pixel differences."""
    for j in range(64):
        y, x = (k*8 for k in divmod(j, 8))
        nearby = [(u, v) for u in range(max(y-16, 0), min(y+16, 56)+1, 2)
                  for v in range(max(x-16, 0), min(x+16, 56)+1, 2)]
        nearby.sort(key=lambda z: (z[0]-y)**2+(z[1]-x)**2)
        u, v = np.array(nearby).T
        require((u[0], v[0]) == (y, x), "Missing origin")
        for i in range(0, len(a), 96):
            sl = slice(i, i+96)
            window = np.lib.stride_tricks.sliding_window_view(a[sl], (8, 8), axis=(1, 2))
            diff = window[:, u, v].astype(np.int32)-b[sl, None, y:y+8, x:x+8]
            cost = np.einsum("nbij,nbij->nb", diff, diff)
            first = cost.argmin(1)
            best, start = cost.min(1), cost[:, 0]
            good = (start > 0) & (best*5 <= 4*start)
            expected = np.column_stack([y-u[first], x-v[first]])*good[:, None]
            equal(step[sl, j], expected.astype(np.int8), "motion offsets")
            equal(gain[sl, j], (start-best)*good, "match gain")


def transport_check(step, gain, horizon):
    """Scatter one vote per pixel, packing priority and raster tie break in an integer."""
    fixed = np.arange(64, dtype=np.uint8).reshape(8, 8).repeat(8, 0).repeat(8, 1)
    home = np.indices((64, 64))
    owners, covers = [], []
    for delta, scores in zip(step, gain, strict=True):
        dy, dx = np.rint(delta.astype(np.float64).T*(horizon/8)).astype(np.int32)
        y, x = home[0]+dy[fixed], home[1]+dx[fixed]
        mask = (scores[fixed] > 0) & (x >= 0) & (y >= 0) & (x < 64) & (y < 64)
        priority = np.zeros((64, 64), dtype=np.int32)
        tile = fixed[mask]
        np.maximum.at(priority, (y[mask], x[mask]), 64*scores[tile]+(63-tile))
        covers.append(priority > 0)
        owners.append(np.where(priority > 0, 63-priority%64, fixed).astype(np.uint8))
    return np.stack(owners), np.stack(covers)


def open_cases():
    pages = cross_data.exam("A")
    h = {"A": cross_data.render(pages["history"].reshape(896, 24, 16))}
    y = {"A": cross_data.render(pages["future"][:, :, 6].reshape(896, 16))}
    truth = targets("right")[1]["correct"]
    objects = {"A": truth.reshape(-1, 16)}
    for w, module, replay, seeds in (("Discs", cross_discs, cross_discs._recording, cross_discs.OPEN),
                                      ("Breakout", fourth_eval, fourth_eval.recording, fourth_eval.FRAMES)):
        h[w], future = module.cases()
        y[w] = future[:, 7].copy()
        objects[w] = []
        for seed in seeds:
            exam, e, tick = replay(seed)
            objects[w].append(exam.things(e, tick+8))
    return h, y, objects, truth


def audit(out):
    history, future, objects, truth = open_cases()
    geometry = {}
    for w in WORLDS:
        with np.load(out/"pred"/f"{w}.npz") as a:
            require(a["digest"].item() == hashlib.sha256(history[w].tobytes()).hexdigest(),
                    "Changed open histories")
            old, last = history[w][:, 15], history[w][:, 23]
            equal(a["early"], old, "frame 16")
            equal(a["last"], last, "frame 24")
            step, gain = a["step"], a["gain"]
            motion_check(old, last, step, gain)
            owner, covered = transport_check(step, gain, HORIZON[w])
            equal(owner, a["owner"], "destination tile")
            equal(covered, a["covered"], "coverage")
            geometry[w] = dict(tiles=int(gain.size), moving=int(np.count_nonzero(gain)),
                               pixels=int(owner.size), covered=int(covered.sum()))
        np.save(out/"pred"/f"target_{w}.npy", future[w])
        print(w, "all open histories, motion matches and projected winners verified", flush=True)
    return history, future, objects, truth, geometry


def pixel_stats(pair, world_last, truth, fixed, shifted):
    """Separate future-conditioned diagnostics. No outputs here feed back to selection."""
    error = (pair.astype(np.float64)-truth[:, None]/255.)**2
    prefer = error[:, 1] < error[:, 0]
    decided = error[:, 1] != error[:, 0]
    changed = shifted != fixed
    moving = np.abs(truth.astype(np.int16)-world_last) >= 16
    stats = dict(pixels=int(truth.size), changed=int(changed.sum()), histories=len(truth),
                 changed_histories=int(changed.any((1, 2)).sum()))
    for name, where in (("all", np.ones_like(changed)), ("moving", moving),
                        ("reassigned", changed), ("both", moving & changed)):
        eligible = where & decided
        item = dict(total=int(where.sum()), eligible=int(eligible.sum()))
        for arm, choice in zip(METHODS, (np.zeros_like(fixed), fixed, shifted), strict=True):
            item[arm] = dict(wins=int(((prefer == choice) & eligible).sum()),
                             sse=float(np.where(choice, error[:, 1], error[:, 0])[where].sum()))
        stats[name] = item
    return stats


def readout(out, maps, tick, w, last, truth):
    ids, hard, pair, whole, base = read(maps, tick, w)
    with np.load(out/"pred"/f"{w}.npz") as geometry:
        owner = geometry["owner"]
    with np.load(out/"pred"/f"{tick}_{w}.npz") as saved:
        equal(saved["ids"], ids, "pair order")
        equal(saved["hard"], hard, "fixed map")
        moved = np.take_along_axis(hard.reshape(len(ids), 64), owner.reshape(len(ids), -1),
                                   axis=1).reshape(owner.shape)
        equal(saved["moved"], moved, "transported map")
        fixed = hard.repeat(8, 1).repeat(8, 2) == ids[:, 1, None, None]
        shifted = moved == ids[:, 1, None, None]
        output = np.take_along_axis(byte(pair), shifted[:, None].astype(int), axis=1)[:, 0]
        images = dict(Whole=whole, Hard=base, Drift=output)
        for k in METHODS:
            equal(saved[k], images[k], "predicted "+k)
    return images, pixel_stats(pair, last, truth, fixed, shifted)


def add(rows):
    if isinstance(rows[0], dict):
        return {k: add([v[k] for v in rows]) for k in rows[0]}
    return sum(rows)


def run(out, maps):
    parent = verify(maps)
    h, y, objects, truth, geometry = audit(out)
    checks = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for t in TICKS:
            photos, diagnostics = {}, {}
            for w in WORLDS:
                photos[w], diagnostics[w] = readout(out, maps, t, w, h[w][:, 23], y[w])
            jobs = {a: pool.submit(score, {w: photos[w][a] for w in WORLDS}, objects, truth)
                    for a in METHODS}
            rows = {a: j.result() for a, j in jobs.items()}
            arms = {}
            for a, (counts, official) in rows.items():
                grouped = group_counts(counts)
                rates = {k: [100*v["hits"]/v["n"] for v in values] for k, values in grouped.items()}
                if a != "Drift":
                    saved = parent["checks"][str(t)]["arms"][a]
                    require(official["counts"] == saved["counts"] and grouped == saved["group_counts"],
                            "Original reference changed")
                arms[a] = dict(**official, groups=rates, group_counts=grouped)
            paired_scores = {a: paired(rows["Drift"][0], rows[a][0]) for a in ("Hard", "Whole")}
            checks[t] = dict(arms=arms, paired=paired_scores, pixel=diagnostics)
            print(t, arms["Drift"]["pct"], flush=True)
    by_arm = {a: [checks[t]["arms"][a] for t in TICKS] for a in METHODS}
    means = {a: {k: float(np.mean([v["pct"][k] for v in by_arm[a]])) for k in METRICS}
             for a in METHODS}
    contrasts = {a: contrast(by_arm["Drift"], by_arm[a]) for a in ("Whole", "Hard")}
    common = sorted(set(contrasts["Whole"]["promising"]) & set(contrasts["Hard"]["promising"]))
    report = dict(arms={}, checks=checks, methods=METHODS, ticks=TICKS, recordings=RECORDINGS,
                  counts={a: add([v["counts"] for v in by_arm[a]]) for a in METHODS},
                  paired=add([checks[t]["paired"] for t in TICKS]), means=means, geometry=geometry,
                  pixel=add([checks[t]["pixel"] for t in TICKS]), vs=contrasts, common=common,
                  general=bool(common) and all(c["general"] for c in contrasts.values()))
    (out/"summary.json").write_text(json.dumps(report, allow_nan=False, separators=(",", ":"))+"\n")
    print(contrasts, flush=True)


if __name__ == "__main__":
    run(**vars(arguments()))
