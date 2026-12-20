"""Task 00224. Audit Coop training, forecasts, component decisions and frozen controls on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

import motion_check as M
from motion_check import C, R, SAVES, read, require


BASE = {name: pair for name, pair in C.RUNS.items() if pair[0] in ("Dense", "Fixed")}
PERSIST = {f"Persist_s{s}": ("Persist", s) for s in (1, 2)}
COOP = {f"Coop_s{s}": ("Coop", s) for s in (1, 2)}
RUNS = BASE | PERSIST | COOP
TILES = np.arange(16)
L, H = np.asarray([(i, j) for i in TILES for j in TILES
                   if j > i and abs(i//4-j//4)+abs(i%4-j%4) == 1]).T


def changes(frames):
    """Integer central differences summed over each tile and its three intervals."""
    a, b = frames[:, :, :-1].astype(np.int32), frames[:, :, 1:].astype(np.int32)
    delta = a-b
    intensity = np.pad(a+b, ((0, 0),)*3 + ((1, 1),)*2, mode="edge")

    def tile_sum(x):
        return x.reshape(len(x), 6, 3, 4, 16, 4, 16).sum((2, 4, 6)).reshape(len(x), 6, 16)

    dx = intensity[..., 1:-1, 2:]-intensity[..., 1:-1, :-2]
    dy = intensity[..., 2:, 1:-1]-intensity[..., :-2, 1:-1]
    direction = np.stack((tile_sum(dx*delta), tile_sum(dy*delta)), -1)
    return direction.astype(float), tile_sum(np.abs(delta))


def components(center, active, direction):
    """Join labels edge by edge, testing cosine without normalizing directions."""
    labels = np.broadcast_to(TILES, active.shape)
    norm2 = (direction**2).sum(-1)
    for i, j in zip(L, H):
        d2 = ((center[..., i, :]-center[..., j, :])**2).sum(-1)
        dot = (direction[..., i, :]*direction[..., j, :]).sum(-1)
        link = active[..., i] & active[..., j] & (d2 <= 100) & (dot > 0)
        link &= 4*dot**2 >= norm2[..., i]*norm2[..., j]
        labels = np.where(link[..., None] & (labels == labels[..., j, None]), labels[..., i, None], labels)
    return labels


def routes(frames, projection, votes):
    """Reconstruct per-tile evidence, pooling, the strongest linked tile and hold timer."""
    frames = frames.reshape(-1, 6, 4, 64, 64)
    direction, mass = changes(frames)
    n = len(frames)
    bins = frames.reshape(n, 6, 4, 16, 4, 16, 4).mean((4, 6), dtype=np.float32)
    bins = bins.reshape(n, 6, 4, 4, 4, 4, 4).swapaxes(4, 5).reshape(n, 6, 4, 16, 16).swapaxes(2, 3)
    dx = np.abs(np.diff(bins, axis=3))
    active = dx.max((3, 4)) > 2
    weight = dx.sum(3)
    basis = np.stack((TILES % 4, TILES//4), -1).astype(np.float32)
    xy = 16*basis[:, None] + 4*basis[None, :] + 1.5
    center = (weight[..., None]*xy).sum(-2) / weight.sum(-1, keepdims=True).clip(min=1)
    labels = components(center, active, direction)
    same = labels[..., :, None] == labels[..., None, :]
    x = bins-bins.mean(3, keepdims=True)
    evidence = np.concatenate((x, np.abs(x), dx), 3).reshape(n, 6, 16, 176)
    evidence /= np.linalg.norm(evidence, axis=-1, keepdims=True).clip(min=1e-12)
    evidence[~active] = 0
    rows = np.arange(n)[:, None]
    choices = np.empty((n, 6, 16, 2), np.uint8)
    remaining = np.full((n, 16), 2)
    for t in range(6):
        if t:
            distance = ((center[:, t, :, None]-center[:, t-1, None])**2).sum(-1)
            distance[~(active[:, t, :, None] & active[:, t-1, None])] = np.inf
            parent = distance.argmin(-1)
            linked = distance.min(-1) <= 100
            evidence[:, t] += .8*linked[..., None]*evidence[rows, t-1, parent]
        z = evidence[:, t] @ projection
        winners = z.reshape(n, 16, 32, 10).argmax(-1) + np.arange(0, 320, 10)
        scores = same[:, t].astype(np.float32) @ votes[winners].sum(-2)
        choices[:, t] = np.argsort(-scores, axis=-1)[..., :2]
        if t:
            priority = np.where(same[:, t] & linked[:, None], mass[:, t, None], -1)
            source = parent[rows, priority.argmax(-1)]
            time = remaining[rows, source]
            keep = (priority.max(-1) >= 0) & (time > 0)
            choices[:, t] = np.where(keep[..., None], choices[rows, t-1, source], choices[:, t])
            remaining = np.where(keep, time-1, 2)
    return labels, choices


def geometry(exam):
    """Read square parts directly from the rendered palette at observed grid ends."""
    ix = R.E[:, None], R.T[:, None] + np.arange(-20, 1, 4)
    frames, centers = exam.frames[ix], exam.xy[ix]
    pixels = frames.reshape(128, 6, 4, 16, 4, 16).swapaxes(3, 4).reshape(128, 6, 16, 256)
    counts = np.stack([(pixels == R.W.COLORS[k]).sum(-1) for k in R.W.PERMS[exam.perm]], -2)
    visible = counts.sum(-1) == 49
    parts = (counts > 0) & visible[..., None]
    edges = parts[..., L] & parts[..., H]
    x, y = centers.transpose(3, 0, 1, 2)
    tile = 4*(y//16) + x//16
    clear = visible & ((tile[..., None] == tile[..., None, :]).sum(-1) == 1)
    distance = ((centers[..., :, None, :]-centers[..., None, :, :])**2).sum(-1)
    paired = clear[..., None] & clear[..., None, :] & ~np.eye(3, dtype=bool)
    a, b = np.triu_indices(3, 1)
    close = paired & (distance <= 256)
    target = exam.visible[R.E, R.T+16] >= .5
    near = close[:, -1].any(-1)
    masks = dict(near_pair=close[..., a, b], far_pair=(paired & ~close)[..., a, b],
                 near16=target & near, far16=target & paired[:, -1].any(-1) & ~near,
                 split_edge=edges, split_object=edges.any(-1))
    return tile, masks, clear, target


def agreement(labels, tile, masks, graph=False):
    at = np.take_along_axis(labels, tile, axis=-1)
    a, b = np.triu_indices(3, 1)
    matched = at[..., a] == at[..., b]
    equal = labels[..., L] == labels[..., H]
    agree = np.broadcast_to(equal[..., None, :], masks["split_edge"].shape)
    whole = ~(~agree & masks["split_edge"]).any(-1)
    rates = [matched[masks[k]].mean() for k in ("near_pair", "far_pair")]
    rates += [agree[masks["split_edge"]].mean(), whole[masks["split_object"]].mean()]
    keys = (("near_component", "far_component", "split_edge_component", "split_object_component")
            if graph else ("near_pair", "far_pair", "split_edge", "split_object"))
    return dict(zip(keys, rates, strict=True))


def tracking(tile, clear, eligible16, pairs, hits, counts, rec):
    """Follow centers for one or two grid steps. Both controls come from the earlier grid."""
    spans = {f"g{t}{t+1}": ([t], [t+1]) for t in range(5)}
    spans.update(pooled4=(range(5), range(1, 6)), pooled8=(range(4), range(2, 6)),
                 last4=([4], [5]), last8=([3], [5]))
    if pairs is not None:
        code = np.take_along_axis(pairs, tile, axis=-1)
    results = {}
    for span, (prev, now) in spans.items():
        if pairs is None and span != "last4":
            continue
        results[span] = {}
        changed = tile[:, prev] != tile[:, now]
        if pairs is not None:
            same = code[:, prev] == code[:, now]
            matches = (code[:, prev, :, None] == code[:, now, None, :]).sum(-2)
            other = (matches-same)/2
        for cond, mask in (("cross", changed), ("stay", ~changed)):
            target = mask & clear[:, prev] & clear[:, now]
            full = target & clear[:, prev].all(-1, keepdims=True)
            n = counts[span][cond]
            require(target.sum() == n["target"][rec] and full.sum() == n["paired"][rec],
                    (rec, span, cond, "Tracking counts"))
            row = {}
            if pairs is not None:
                a, b = same[full].mean(), other[full].mean()
                row.update(target_only=same[target].mean(), retained=a, control=b, adjusted=a-b)
            if span == "last4":
                keep = target[:, 0] & eligible16
                require(keep.sum() == n["forecast"][rec], (rec, cond, "Tracking forecast count"))
                row["accuracy16"] = hits[:, keep].mean(1)
            results[span][cond] = row
    return results


def grouped(rows):
    """Keep one score per save and average equally over recordings and assignments."""
    def mean(values, index):
        if isinstance(values[0], dict):
            return {key: mean([v[key] for v in values], index) for key in values[0]}
        value = np.mean(values, axis=0)
        return np.mean(value) if index is None else np.broadcast_to(value, (6,))[index]

    return dict(mean=mean(rows, None), by_save={str(t): mean(rows, j) for j, t in enumerate(SAVES[-6:])})


def diagnostics(roots, out):
    """Verify all observed choices and recount proximity and split-object statistics.

    Deterministic paths were already checked for equality across seeds and saves.
    Read the paths once per arm. The scored positions still vary at every save.
    """
    saved, tracked = read(out / "cooperation.json"), read(out / "tracking.json")
    for table in (saved, tracked):
        require(table["runs"].keys() == RUNS.keys() and table["recordings"] == list(R.SEEDS)
                and table["assignments"] == [3, 4, 5] and table["saves"] == list(SAVES[-6:]),
                "Cooperation or tracking schedule")
    paths, hits = {}, {}
    for name, (arm, _) in RUNS.items():
        folder = roots[name] / name
        scores = []
        for tick in SAVES[-6:]:
            with np.load(folder / f"forecast_{tick}.npz", allow_pickle=False) as data:
                scores.append(data["hit"][:, :, :, 1])
                if arm != "Dense" and arm not in paths:
                    paths[arm] = data["paths"][:, :, :, :6]
        hits[name] = np.stack(scores)
    _, buffers = C.initial(1)["Fixed"]
    projection, votes = (buffers[C.MLP+k].numpy() for k in ("projection", "votes"))
    totals, traces = ({name: [] for name in RUNS} for _ in range(2))
    for i, seed in enumerate(R.SEEDS):
        for p in range(6):
            exam = R.W.exam(seed, p)
            frames = exam.frames[R.E[:, None], R.T[:, None]+np.arange(-23, 1)]
            labels, expected = routes(frames, projection, votes)
            np.testing.assert_array_equal(expected, paths["Coop"][i, p], err_msg=f"Coop routes {seed}/{p}")
            if p < 3:
                continue
            tile, masks, clear, eligible = geometry(exam)
            for k, mask in masks.items():
                require(mask.sum() == saved["counts"][k][i] > 0, (seed, p, k, "Case count"))
            graph = agreement(labels, tile, masks, graph=True)
            for k, source in zip(graph, ("near_pair", "far_pair", "split_edge", "split_object"), strict=True):
                require(saved["counts"][k][i] == masks[source].sum(), (seed, p, k, "Component count"))
            pair, codes = {"Dense": {}}, {"Dense": None}
            for arm, choices in paths.items():
                low, high = np.sort(choices[i, p], axis=-1).astype(int).transpose(3, 0, 1, 2)
                codes[arm] = 20*low+high
                pair[arm] = agreement(codes[arm], tile, masks)
            pair["Coop"].update(graph)
            for name, (arm, _) in RUNS.items():
                hit = hits[name][:, i, p]
                reading = {k: hit[:, masks[k]].mean(1) for k in ("near16", "far16")}
                totals[name].append({**pair[arm], **reading})
                traces[name].append(tracking(tile, clear, eligible, codes[arm], hit, tracked["counts"], i))
    for name in RUNS:
        R.verify_summary(grouped(totals[name]), saved["runs"][name], name+"/cooperation")
        R.verify_summary(grouped(traces[name]), tracked["runs"][name], name+"/tracking")
    print("Matched 294,912 observed tile choices, component rates, all tracking, split squares and proximity scores")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "previous", "motion"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    out, previous, motion = args.out, args.previous, args.motion
    roots = {name: previous if name in BASE else motion if name in PERSIST else out for name in RUNS}
    M.frozen(previous, (1, 2), args.train_only, runs=BASE)
    M.frozen(motion, (1, 2), args.train_only, runs=PERSIST, source="vm-00208")
    M.training(out, previous, PERSIST | COOP, runs=RUNS, roots=roots)
    if args.train_only:
        return
    tracking = read(out / "tracking.json")
    require(tracking["runs"].keys() == read(out / "summary.json").keys() == RUNS.keys(), "Expected eight runs")
    require(read(out / "ablated.json").keys() == {r for r in RUNS if not r.startswith("Dense")},
            "Expected six ablation runs")
    M.latency(out, RUNS)
    tasks = [(roots[name] / name, out, tracking, False) for name in RUNS]
    if args.workers == 1:
        results = [M.evaluation(*job, runs=RUNS) for job in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(M.evaluation, *task, runs=RUNS) for task in tasks]
            results = [job.result() for job in jobs]
    signatures = {}
    for arm, signature, _ in results:
        require(signatures.setdefault(arm, signature) == signature, (arm, "Paths differ across seeds"))
    total = sum(n for _, _, n in results)
    print(f"Verified {total} archives, {total*24*128*3:,} scored images, {len(RUNS)*128*3:,} movie frames,"
          " both forecast tables, latencies and pooled four-tick tracking", flush=True)
    diagnostics(roots, out)


if __name__ == "__main__":
    main()
