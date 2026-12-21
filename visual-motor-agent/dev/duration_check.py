"""Task 00237. Read-only CPU audit of the longer shared visual trajectory.

Rebuild the edge subsets, displacement detector, projection and decision
without using the duration evaluator or the vm-00221 follow-up scripts.
"""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from challenge_check import compare, read, require
from duration_train import load
import width_check as W
import wm_measures


TICKS = (40000, 50000, 60000, 70000, 80000)
GRID = np.indices((64, 64))[::-1].transpose(1, 2, 0) + .5


def draws():
    """There are 497 eligible four-frame starts in each 500-frame episode."""
    ranks = np.random.Generator(np.random.PCG64([1, 234])).integers(64*497, size=(80000, 3, 16))
    return (ranks//497)*500 + ranks%497


def optimizer(state, parameters):
    group, = state["param_groups"]
    params = list(parameters)
    require(group["params"] == list(range(len(params))) and set(state["state"]) == set(group["params"])
            and group["lr"] == .0001 and group["weight_decay"] == 0 and tuple(group["betas"]) == (.9, .999)
            and group["eps"] == 1.e-8, "AdamW settings")
    for i, p in enumerate(params):
        row = state["state"][i]
        require(row["step"].item() == 80000, (i, "AdamW clock"))
        for k in ("exp_avg", "exp_avg_sq"):
            moment = row[k]
            require(moment.shape == p.shape and moment.dtype == p.dtype and torch.isfinite(moment).all()
                    and (k != "exp_avg_sq" or (moment >= 0).all()), (i, k))


@torch.inference_mode()
def next_loss(net, clips):
    """Forward only. Weight the four individual errors by that pixel's temporal range."""
    x = torch.from_numpy(clips.reshape(48, 4, 64, 64)).float()/255
    y = net.hand(net.eye(x)).numpy().reshape(clips.shape)
    truth = clips.astype(np.float64)/255
    weight = 1 + 8*np.ptp(truth, axis=2)
    error = ((y-truth)**2).mean(2)
    return np.array([np.average(e, weights=w) for e, w in zip(error, weight, strict=True)])


def training(out, vision, cache, models):
    info = read(out / "vision.json")
    ref = read(vision / "vision.json")
    starts = draws()
    tapes = [np.load(cache / f"{d}.npy", mmap_mode="r") for d in W.DOMAINS]
    require(all(t.shape == (32000, 64, 64) and t.dtype == np.uint8 for t in tapes), "Tape dimensions")
    hashes = {d: W.digest(t) for d, t in zip(W.DOMAINS, tapes, strict=True)}
    source = W.digest((vision / "vision_40000.pt").read_bytes())
    expected = dict(seed=1, domains=list(W.DOMAINS), cell=16, frames=hashes, model=ref["model"],
                    parameters=1414148, starts=W.digest(starts), source_sha256=source,
                    saves=list(TICKS), rates=[[1, 30000, .0003], [30001, 80000, .0001]])
    compare(expected, {k: info[k] for k in expected}, "vision.json")
    require(hashes == ref["frames"] and ref["starts"] == W.digest(starts[:40000]), "Original digests")
    np.testing.assert_array_equal(np.load(out / "starts.npy"), starts, strict=True)
    np.testing.assert_array_equal(np.load(vision / "starts.npy"), starts[:40000], strict=True)
    loss = np.load(out / "losses.npy")
    require(loss.shape == (80000, 3) and loss.dtype == np.float32 and np.isfinite(loss).all()
            and (loss >= 0).all(), "Loss trace")
    np.testing.assert_array_equal(np.load(vision / "losses.npy"), loss[:40000], strict=True)
    W.log_check(out / "train.log", loss)
    if (out / "train.log").exists():
        log = (out / "train.log").read_text()
        for tick in (10000, 20000, 30000, 40000):
            require(f"Matched all parameters and losses through {tick}" in log, (tick, "Replay confirmation"))
    old = torch.load(vision / "vision_40000.pt", map_location="cpu", weights_only=True)
    torch.testing.assert_close(models[40000].state_dict(), old["state"], rtol=0, atol=0)
    for tick, net in models.items():
        require(net.cfg == ref["model"] and not net.training and not hasattr(net, "predictor")
                and all(not p.requires_grad and p.device.type == "cpu" for p in net.parameters())
                and sum(p.numel() for p in net.parameters()) == 1414148, (tick, "Frozen visual model"))
        if tick < 80000:
            clips = np.stack([t[s[:, None]+np.arange(4)] for t, s in zip(tapes, starts[tick], strict=True)])
            # CUDA and CPU convolutions differ slightly. This cross-device
            # check is separate from the exact 40k trace comparison above.
            np.testing.assert_allclose(next_loss(net, clips), loss[tick], rtol=.005, atol=5.e-7)
    optimizer(torch.load(out / "optimizers_80000.pt", map_location="cpu", weights_only=True),
              models[80000].parameters())
    print("Verified 3,840,000 draws, input digests, 40k weights and losses, continuation losses and final AdamW")


def wrap(v):
    return v-64*np.floor((v+32)/64)


def centers(images):
    """Find two discs per image with circular row sums and two centroid refinements."""
    mask = images >= 58
    padded = np.pad(mask, ((0, 0), (9, 9), (9, 9)), mode="wrap")
    integral = np.pad(padded.cumsum(axis=2, dtype=np.int16), ((0, 0), (0, 0), (1, 0)))
    score = np.zeros_like(mask, dtype=np.int16)
    for dy in range(-9, 10):
        side = int(math.sqrt(9.5**2-dy**2))
        row = integral[:, 9+dy:73+dy]
        score += row[..., 10+side:74+side] - row[..., 9-side:73-side]
    objects = []
    for i in range(2):
        best = score.reshape(len(images), -1).argmax(1)
        points = GRID.reshape(-1, 2)[best]
        for j, center in enumerate(points):
            pixels = GRID[mask[j]]
            for _ in range(2):
                offset = wrap(pixels-center)
                local = offset[(offset**2).sum(1) <= 121]
                if len(local):
                    center += local.mean(0)
            if i == 0:
                score[j][(wrap(GRID-center)**2).sum(2) < 196] = -1
        objects.append(points % 64)
    return np.stack(objects, axis=1)


def reorder(left, right):
    cost = (wrap(left[:, :, None]-right[:, None])**2).sum(3)
    return cost[:, 0, 0]+cost[:, 1, 1] > cost[:, 1, 0]+cost[:, 0, 1]


def tracks(clips):
    """Use only observed pixels to locate the first and last centers and extrapolate."""
    a, b = centers(clips[:, 0]), centers(clips[:, -1])
    b = np.where(reorder(a, b)[:, None, None], b[:, ::-1], b)
    delta = wrap(b-a)
    return a, delta, (b+16*delta/3) % 64


def straight(path):
    require(path.shape[1:] == (20, 2, 2), "Expected 19 two-disc increments")
    baseline = wrap(path[:, 1]-path[:, 0])
    keep = np.ones((len(path), 2), bool)
    for i in range(1, 19):
        step = wrap(path[:, i+1]-path[:, i])
        keep &= np.max(np.abs(step-baseline), axis=-1) <= 1.e-8
    return keep


def track_errors(estimate, path):
    """Assign tracks by start once. Target positions never enter the extrapolator."""
    first, delta, future = estimate
    reverse = reorder(path[:, 0], first)[:, None, None]
    move = np.where(reverse, delta[:, ::-1], delta)
    destination = np.where(reverse, future[:, ::-1], future)
    return (np.linalg.norm(move-wrap(path[:, 3]-path[:, 0]), axis=2),
            np.linalg.norm(wrap(destination-path[:, -1]), axis=2))


def stats(x):
    return dict(n=x.size, within_one=int((x <= 1).sum()), within_two=int((x <= 2).sum()),
                mean=float(x.mean()), median=float(np.quantile(x, .5)), p90=float(np.quantile(x, .9)))


def motion(records):
    runs, errors, projected = {}, defaultdict(list), defaultdict(list)
    masks = []
    for rec, (path, original, decoded) in records.items():
        masks.append(straight(path))
        row = dict(stationary=np.linalg.norm(wrap(path[:, 3]-path[:, 0]), axis=2))
        for k, estimate in (("original", original), ("reconstructed", decoded)):
            row[k], error = track_errors(estimate, path)
            projected[k].append(error)
        for key, value in row.items():
            errors[key].append(value)
        runs[str(rec)] = {key: stats(value) for key, value in row.items()}
    eligible = np.vstack(masks)
    require(eligible.size == 2048 and eligible.sum() == 452, "Discs histories")
    projection = {}
    for name, parts in projected.items():
        x = np.vstack(parts)
        projection[name] = dict(all=stats(x), straight=stats(x[eligible]), other=stats(x[~eligible]))
    return dict(runs=runs, total={k: stats(np.vstack(v)) for k, v in errors.items()}), projection


def groups(clips, prediction, materials=None, bodies=None):
    """Gather the brighter and darker endpoints of every qualifying pair.

    For text, the brighter endpoint belongs to exactly one visible glyph.
    For Discs, a dot at either end takes precedence over a painted disc.
    """
    _, t, h, w = clips.shape
    require(t == 4 and min(h, w) >= 2 and prediction.shape == clips.shape, "Four-frame pairs")
    x = clips.astype(np.int16)
    horizontal = np.flatnonzero(np.abs(x[..., 1:]-x[..., :-1]) >= 32)
    vertical = np.flatnonzero(np.abs(x[..., 1:, :]-x[..., :-1, :]) >= 32)
    left = horizontal+horizontal//(w-1)
    top = vertical+w*(vertical//((h-1)*w))
    a, b = np.r_[left, top], np.r_[left+1, top+w]
    x, y = x.ravel(), prediction.ravel().astype(np.int16)
    rising = x[b] > x[a]
    lo, hi = np.where(rising, a, b), np.where(rising, b, a)
    contrast, aligned = x[hi]-x[lo], y[hi]-y[lo]
    error = np.square(x-y, dtype=np.int32)
    squared = error[lo]+error[hi]
    changed = np.any(clips != clips[:, :1], axis=1).ravel()

    def across(i):
        return changed[i//(t*h*w)*(h*w)+i%(h*w)]

    moving = across(lo) | across(hi)
    masks = dict(all=np.ones(len(lo), bool), changed=moving, steady=~moving)
    if materials is None:
        require((h, w) == (64, 64) and (x[hi] == W.INK).all() and (x[lo] == W.BACKGROUND).all(),
                "Expected paper and printed ink")
        # Each batch starts on a page boundary.
        age = hi//4096 % 16 - (hi//1024 % 4)*4 - hi//16 % 4
        require(((age >= 0) & (age <= 15)).all(), "Ink before its cell is due")
        masks.update(new=age == 0, old=age > 0)
        masks.update({f"age_{i}": age == i for i in range(16)})
    else:
        m, p = materials.ravel(), bodies.ravel()
        dot = (m[lo] == 3) | (m[hi] == 3)
        food = (m[lo] == 0) & (m[hi] == 1)
        checker = (m[lo] == 0) & (m[hi] == 2)
        require((dot | food | checker).all(), "Unexpected material pair")
        inside = p[lo] == p[hi]
        bare = (m[lo] == 0) | (m[hi] == 0)
        masks.update(checker_interior=checker & inside, checker_rim=checker & ~inside,
                     dot_plain=dot & bare, dot_mixed=dot & ~bare)
        for name, flag in (("dot", dot), ("food", food), ("checker", checker)):
            masks[name] = flag
            masks[name+"_changed"] = flag & moving
            masks[name+"_steady"] = flag & ~moving
    return {k: dict(pairs=int(keep.sum()), changed_pairs=int((moving & keep).sum()),
                    contrast=int(contrast[keep].sum()), aligned=int(aligned[keep].sum()),
                    edge_sse=int(squared[keep].sum())) for k, keep in masks.items()}


def subsets(parts, edges):
    sums = defaultdict(Counter)
    for part in parts:
        for name, stats in part.items():
            sums[name].update(stats)
    for k in ("pairs", "contrast", "aligned", "edge_sse"):
        require(sums["all"][k] == edges[k], ("Split edge totals", k))
    for r in sums.values():
        r["share_pct"] = 100*r["pairs"]/edges["pairs"]
        r["contrast_pct"] = 100*r["aligned"]/r["contrast"] if r["contrast"] else None
        r["edge_rmse"] = math.sqrt(r["edge_sse"]/(2*r["pairs"])) if r["pairs"] else None
    return dict(sums)


def materials(exam, e, s, clips):
    """Reconstruct each disc body from the continuous centers and pixel-center grid."""
    require(exam.cfg.bg == 21 and exam.cfg.grey == 94 and list(exam.kinds) == [0, 0, 1, 1],
            "Expected two food and two poison discs")
    checker = (np.indices((64, 64))//2).sum(0) % 2 == 0
    material = np.where(clips == 21, 0, 3).astype(np.uint8)
    body = np.zeros_like(material)
    for j in range(4):
        pos = exam.state["pos"][e, s+13+j]
        for i in range(4):
            dx = wrap(GRID[..., 0]-pos[:, i, 0, None, None])
            dy = wrap(GRID[..., 1]-pos[:, i, 1, None, None])
            inside = dx*dx+dy*dy <= exam.rad[e, i, None, None]**2
            require(not body[:, j][inside].any(), "Overlapping discs")
            body[:, j][inside] = i+1
            painted = inside if i < 2 else inside & checker
            require((clips[:, j][painted] == 94).all(), "Wrong disc mask")
            material[:, j][painted] = 1 if i < 2 else 2
    return material, body


def offset_counts(rows):
    shift = np.concatenate(rows)  # [tracks, four frames, xy], missed detections are NaN
    valid = np.isfinite(shift).all(-1)
    distance = np.linalg.norm(shift, axis=2)
    frames = [dict(n=len(shift), exact=int((distance[:, j] == 0).sum()),
                   within2=int((distance[:, j] <= 2).sum()), missing=int((~valid[:, j]).sum()))
              for j in range(4)]
    pairs = valid[:, 1:] & valid[:, :-1]
    mismatch = (shift[:, 1:] != shift[:, :-1]).any(-1)
    return dict(offsets_per_frame=frames,
                adjacent=dict(paired=int(pairs.sum()), changed_offset=int((mismatch & pairs).sum())))


def recordings(shared, models):
    """Read each recording once and evaluate all frozen saves on the same clips."""
    quality, objects = defaultdict(dict), defaultdict(dict)
    subsets_by_tick, positions, paths = defaultdict(list), defaultdict(list), defaultdict(dict)
    for world, kind in (("court", "ball"), ("discs", "food")):
        originals, images, hits = [], defaultdict(list), defaultdict(dict)
        for rec in W.OPEN:
            exam, indexes, _ = W.motion_reference(shared, world, rec)
            e, s = indexes["episodes"], indexes["origins"]
            clips = exam.frames[e[:, None], s[:, None]+np.arange(13, 17)]
            originals.append(clips)
            decoded = {k: W.reconstruct(net, clips) for k, net in models.items()}
            things = [item for item in exam.things(e, s+16) if item["kind"] == kind]
            for k, pred in decoded.items():
                images[k].append(pred)
                hits[k][str(rec)] = W.objects(pred[:, -1], things)
            if world == "discs":
                mat, bodies = materials(exam, e, s, clips)
                history = exam.frames[e[:, None], s[:, None]+np.arange(-3, 1)]
                raw = tracks(history)
                path = exam.state["pos"][e[:, None], s[:, None]+np.arange(-3, 17), :2]
                for k, net in models.items():
                    subsets_by_tick[k].append(groups(clips, decoded[k], mat, bodies))
                    paths[k][rec] = path, raw, tracks(W.reconstruct(net, history))
                for j in range(4):
                    # Score the integer center offset for both foods in every slot.
                    food = [obj for obj in exam.things(e, s+13+j) if obj["kind"] == "food"]
                    require(len(food) == 2 and all(obj["ok"].all() for obj in food), "Food visibility")
                    for k, pred in decoded.items():
                        if j == 0:
                            positions[k].append(np.empty((512, 4, 2)))
                        for i, obj in enumerate(food):
                            shift, gain = wm_measures.locate(pred[:, j], obj)
                            positions[k][-1][i::2, j] = np.where(gain[:, None] > 0, shift, np.nan)
            del exam
        truth = np.concatenate(originals)
        for k, frames in images.items():
            quality[k][world] = W.edges(truth, np.concatenate(frames))
            rows = hits[k]
            objects[k][kind] = dict(recordings=rows, held=fmean(r["held"] for r in rows.values()),
                                    lost=fmean(r["lost"] for r in rows.values()))
    results = {}
    for k in models:
        objects[k]["objects_pass"] = min(objects[k][d]["held"] for d in ("ball", "food")) >= .9
        split = dict(discs=subsets(subsets_by_tick[k], quality[k]["discs"]), food=offset_counts(positions[k]))
        rates, projection = motion(paths[k])
        results[k] = dict(objects=objects[k], edges=quality[k], split=split, motion=rates, projection=projection)
    return results


def complete(row, net, path, prose):
    text, edges = W.lettering(net, prose, path)
    clips = W.pages(prose).reshape(-1, 4, 64, 64)
    decoded = W.reconstruct(net, clips)
    parts = [groups(clips[i:i+64], decoded[i:i+64]) for i in range(0, len(clips), 64)]
    row["edges"]["text"] = edges
    row["split"]["text"] = subsets(parts, edges)
    with torch.inference_mode():
        z = net.eye(torch.zeros(1, 4, 64, 64))
    require(z.shape == (1, 64, 4, 4) and z.dtype == torch.float32, "Visual code dimensions")
    row.update(text=text, width=z.shape[1], code_bytes=z.nbytes, parameters=sum(p.numel() for p in net.parameters()),
               passed=text["text_pass"] and row["objects"]["objects_pass"],
               mean_edge_rmse=fmean(row["edges"][d]["edge_rmse"] for d in W.DOMAINS))
    return row


def reference(row, vision, width):
    """Check every prior measurement. Serialization can differ after a faithful replay."""
    source = read(width / "width.json")["widths"]["64"]
    require(source["text"]["codec"] == W.digest((vision / "vision_40000.pt").read_bytes()), "W64 digest")
    source["text"]["codec"] = row["text"]["codec"]
    for k in ("split", "motion", "projection"):
        source[k] = read(width / "followup" / f"{k}.json")
    compare(source, row, "vm-00221")


def decision(rows):
    old, new = rows["40000"], rows["80000"]
    before, after = old["mean_edge_rmse"], new["mean_edge_rmse"]
    food = [r["split"]["discs"]["food"]["contrast_pct"] for r in (old, new)]
    scores = {}
    for name in ("displacement", "projection_all", "projection_straight"):
        if name == "displacement":
            a, b = (r["motion"]["total"]["reconstructed"] for r in (old, new))
        else:
            a, b = (r["projection"]["reconstructed"][name.split("_")[1]] for r in (old, new))
        require(a["n"] == b["n"], "Mismatched targets")
        scores[name] = dict(median_change=b["median"]-a["median"], within_two_change=b["within_two"]-a["within_two"],
                            median_improved=b["median"] < a["median"], within_two_improved=b["within_two"] > a["within_two"])
    return dict(start=40000, end=80000, edge_rmse_reduction_pct=100*(1-after/before),
                checks_pass=new["passed"], visibly_promising=new["passed"] and after*100 <= before*95,
                food_contrast_gain_pp=food[1]-food[0], food_gain_at_least_5pp=food[1]-food[0] >= 5, motion=scores)


def main(out, vision, shared, corpus, width, cache):
    report = read(out / "duration.json")
    models = {tick: load(out, tick, "cpu") for tick in TICKS}
    training(out, vision, cache, models)
    raw = corpus.read_bytes()
    require(W.digest(raw) == W.CORPUS_SHA256, "Training corpus")
    prose = np.array([W.ALPHABET.index(c) for c in raw[:4096].decode("ascii")])
    data = recordings(shared, models)
    rows = {}
    for t, model in models.items():
        row = rows[str(t)] = complete(data[t], model, out / f"vision_{t}.pt", prose)
        if t == 40000:
            reference(row, vision, width)
        compare(row, report["checkpoints"][str(t)], f"duration/{t}")
        print(t, "verified objects, letters, edge groups, offsets, 2048 displacements and projections")
    result = decision(rows)
    compare(dict(saves=list(TICKS), width=64, grid=4, clip_frames=4, edge_threshold=32, original_bytes=16384,
                 checkpoints=rows, decision=result), report, "duration.json")
    print("Verified duration decision", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "vision", "shared", "corpus", "width", "cache"):
        parser.add_argument("--"+arg, type=Path, required=True)
    torch.set_num_threads(4)
    main(**vars(parser.parse_args()))
