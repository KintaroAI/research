"""Tasks 00235 and 00238. CPU audit of the frozen source, training traces and three-world contests.

Only activity_END.json is written. Winner changes compare consecutive contests
within each interval, separating crossings into a new world from uninterrupted
visits. A swap replaces one member, regardless of subsequent changes of rank.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from challenge_training import hash_row, load, rankings, read, require, team_trace
import latent_wm as L
from pages_inputs import HASHES
from pages_teams import activity
import shared_vision
from world.printed_world import corpus as characters, render


WORLDS = ("court", "discs", "text")
SAVES = (0, 6000, 30000, 60000, 120000, 150000, 176000, 178000, 180000,
         210000, 240000, 242000, 246000)
TRACE = (180000, 240000, 246000)
STAGES = (("joint", 0, 180000), ("withheld", 180000, 240000), ("return", 240000, 246000))
WIDTH = 2699200


def plan(seed):
    """Independent schedule indexed by the 500-frame episode number."""
    require(seed in (1, 2), "Unknown training seed")
    moving = ("court", "discs") if seed == 1 else ("discs", "court")
    result = []
    for k in range(492):
        if k < 360:
            result.append((*moving, "text")[(k//4) % 3])
        elif k < 480:
            result.append(moving[(k//4) % 2])
        else:
            result.append("text")
    return result


def source(vision, size=20):
    require(size in (4, 20), "Expected four or twenty predictors")
    tick = 80000 if size == 4 else 40000
    path = vision / f"vision_{tick}.pt"
    with path.open("rb") as f:
        base = hashlib.file_digest(f, "sha256").hexdigest()
    if size == 4:
        require(base == shared_vision.SHA256, "Wrong shared vision source")
    else:
        report = read(vision / "letters.json")
        require(report["accepted"] and report["tick"] == tick and report["cell"] == 16
                and report["checkpoints"][str(tick)]["codec"] == base, "Wrong shared vision source")
    data = load(path)
    cfg = data["model"]
    require((data["seed"], data["tick"], data["cell"], data["domains"]) == (1, tick, 16, WORLDS)
            and cfg["clip"] == 4 and cfg["block"] == 8, "Unexpected visual interface")
    model = L.Model(cfg)
    require(L.n_params(model.predictor) == WIDTH, "Unexpected predictor size")
    del model.predictor
    model.load_state_dict(data["state"])
    require(all(torch.isfinite(p).all() for p in model.parameters()), "Nonfinite vision weights")
    return base, cfg, L.n_params(model)


def initial(seed, cfg, size=20):
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(23300+seed).get_state())
        hashes = [hash_row(torch.nn.utils.parameters_to_vector(
            L.Model(cfg).predictor.parameters()).detach()) for _ in range(size)]
    require(len(set(hashes)) == size, "Identical initial predictors")
    return hashes


def episodes(cache, seed, corpus, names):
    """Use the separately regenerated motion tapes. Rebuild each printed episode from its offset."""
    tapes = {}
    for d in WORLDS[:2]:
        key = f"{d}_s{seed}"
        frames = np.load(cache / f"{key}.npy", mmap_mode="r", allow_pickle=False)
        require(frames.shape == (90000, 64, 64) and frames.dtype == np.uint8
                and hashlib.sha256(frames).hexdigest() == HASHES[key], f"Wrong input {key}")
        tapes[d] = frames
    train = characters("train", corpus)
    pos = dict(court=0, discs=0, text=0 if seed == 1 else 200000)
    for d in names:
        i = pos[d]
        pos[d] += 500
        yield render(train[i:i+500], 16) if d == "text" else tapes[d][i:i+500]


def pixel_score(pixels, target, expected):
    require(pixels.shape == (len(expected), 8, 64, 64) and pixels.dtype == np.float32
            and target.shape == (8, 64, 64) and np.isfinite(pixels).all(), "Invalid probe sample")
    mse = np.square(pixels - target.astype(np.float64)/255.).mean((1, 2, 3))
    np.testing.assert_allclose(mse, expected, rtol=2.e-6, atol=1.e-10)


def inputs(folder, stream, contests, samples, end, size=20):
    """Recompute every ready marker and every saved comparison against the true next eight frames."""
    indices = np.arange(0, len(contests["origin"]), 500)
    np.testing.assert_array_equal(indices, samples["indices"], strict=True)
    require(len(samples["pixels"]) == len(indices), "Wrong sample count")
    origins = contests["origin"][indices]
    stream_hash = hashlib.sha256()
    prefixes = {}
    for ep, frames in zip(range(end//500), stream, strict=True):
        if ep == 0:
            prefixes["0"] = hashlib.sha256(frames[:32]).hexdigest()
            with np.load(folder / "calibration.npz", allow_pickle=False) as f:
                errors, selected, pixels = f["errors"], f["selected"], f["pixels"]
            require(errors.shape == (size,) and np.isfinite(errors).all() and np.unique(errors).size == 1,
                    "Expected a cold calibration tie")
            np.testing.assert_array_equal(selected, np.argsort(errors, kind="stable")[[0, 1, -1]], strict=True)
            pixel_score(pixels, frames[24:32], errors)
            np.testing.assert_array_equal(pixels, np.broadcast_to(pixels[:1], pixels.shape))
        stream_hash.update(frames)
        tick = (ep+1)*500
        if tick in SAVES:
            prefixes[str(tick)] = stream_hash.hexdigest()
        for i in np.flatnonzero(origins//500 == ep):
            t = int(origins[i] % 500)
            pixel_score(samples["pixels"][i], frames[t+1:t+9], contests["errors"][indices[i]])
    for tick, value in prefixes.items():
        require((folder / f"ready_{tick}").read_text().strip() == value, f"Input changed at {tick}")
    return selected, prefixes


def trace(folder, name, end):
    with np.load(folder / f"{name}_{end}.npz", allow_pickle=False) as f:
        data = dict(f)
    for t in TRACE:
        if t < end:
            with np.load(folder / f"{name}_{t}.npz", allow_pickle=False) as early:
                require(set(early.files) == set(data), "Inconsistent trace fields")
                length = dict(training=t//500*469, contests=t//500*30-1, samples=(t//500*30+498)//500)[name]
                for k in data:
                    np.testing.assert_array_equal(early[k], data[k][:length], strict=True)
    return data


def decisions(seed, selected, train, contests, end, size=20):
    base = np.arange(0, end, 500)[:, None]
    starts = (base + np.arange(469)).ravel()
    origins = (base + np.arange(23, 488, 16)).ravel()[1:]
    np.testing.assert_array_equal(train["starts"], starts, strict=True)
    np.testing.assert_array_equal(contests["origin"], origins, strict=True)
    for key, width in (("ids", 4), ("after", 3), ("errors", 4)):
        require(contests[key].shape == (len(origins), width), f"Invalid contest {key}")
    require(contests["swap"].shape == origins.shape and train["ids"].shape == (len(starts), 3),
            "Invalid trace dimensions")
    require(train["losses"].shape == (len(starts), 3, 2), "Invalid training loss shape")
    for a in (train["losses"], contests["errors"]):
        require(a.dtype == np.float32 and np.isfinite(a).all() and a.min() >= 0, "Invalid loss")
    winners = rankings(seed, selected, contests, None, size)
    team_trace(selected, contests, starts, train["ids"])
    return winners


def metrics(folder, train, names, end, size=20):
    with (folder / "metrics.jsonl").open() as rows:
        for k in range(1, end//1000+1):
            r = json.loads(next(rows))
            require((r["tick"], r["domain"], r["updates"], r["contests"])
                    == (k*1000, names[2*k-1], k*938, k*60-1), "Wrong counters or world")
            batch = slice((k-1)*938, k*938)
            np.testing.assert_array_equal(r["counts"], np.bincount(train["ids"][batch].ravel(), minlength=size))
            np.testing.assert_array_equal(r["losses"], train["losses"][batch].mean((0, 1)))


def snapshots(folder, meta, hashes, active, end, size=20):
    """A row and its private moments may change only during intervals when that ID trained."""
    previous = moments_before = np.zeros(size, np.int64)
    moment_hashes = None
    for tick in SAVES:
        if tick > end:
            break
        n = tick//500*469
        d = load(folder / f"{tick}.pt")
        require(all(d[k] == v for k, v in dict(**meta, tick=tick, updates=n).items()), f"Wrong save at {tick}")
        np.testing.assert_array_equal(d["active"].numpy(), active[max(n-1, 0)].astype(np.int64), strict=True)
        counts = np.bincount(active[:n].ravel(), minlength=size)
        np.testing.assert_array_equal(d["steps"].numpy(), counts, strict=True)
        weights = d["weights"]
        require(weights.shape == (size, WIDTH) and weights.dtype == torch.float32
                and np.isfinite(weights.numpy()).all(), "Invalid weights")
        latest = [hash_row(row) for row in weights]
        np.testing.assert_array_equal(np.not_equal(latest, hashes), counts > previous)
        hashes, previous = latest, counts
        if tick in TRACE:
            opt = load(folder / f"optimizers_{tick}.pt")
            np.testing.assert_array_equal(opt["steps"].numpy(), counts, strict=True)
            moments = opt["moments"].numpy()
            require(moments.shape == (size, 2, WIDTH) and moments.dtype == np.float32
                    and np.isfinite(moments).all() and moments[:, 1].min() >= 0, "Invalid AdamW moments")
            for k in (0, 1):
                np.testing.assert_array_equal(np.any(moments[:, k] != 0, axis=1), counts > 0)
            current = [hash_row(row) for row in opt["moments"]]
            if moment_hashes is not None:
                np.testing.assert_array_equal(np.not_equal(current, moment_hashes), counts > moments_before)
            moment_hashes, moments_before = current, counts


def interval(names, train, contests, winners, lo, hi, size=20):
    """Winner fractions use contests. Active fractions count presence in the trio per update."""
    names = np.asarray(names)
    starts, origins = train["starts"], contests["origin"]
    u = (lo <= starts) & (starts < hi)
    c = (lo <= origins) & (origins < hi)
    current, voted = names[starts[u]//500], names[origins[c]//500]
    active, first, swap = train["ids"][u], winners[c], contests["swap"][c]
    same = voted[1:] == voted[:-1]
    changed = first[1:] != first[:-1]
    rows = {}
    for domain in ("overall", *WORLDS):
        which = voted == domain if domain != "overall" else np.ones(len(first), bool)
        if not which.any():
            continue
        ids = active[current == domain] if domain != "overall" else active
        n, steps = int(which.sum()), len(ids)
        wins = np.bincount(first[which], minlength=size)
        seen = np.bincount(ids.ravel(), minlength=size)
        team = sorted(range(size), key=lambda i: (-wins[i], i))[:3]
        within, entering = which[1:] & same, which[1:] & ~same
        rows[domain] = dict(contests=n, updates=steps, wins=wins.tolist(), active=seen.tolist(),
                            win_share=(wins/n).tolist(), active_fraction=(seen/steps).tolist(),
                            team=team, leader_share=float(wins[team[0]]/n), team_share=float(wins[team].sum()/n),
                            active_ids=int((seen > 0).sum()), winning_ids=int((wins > 0).sum()),
                            swaps=int((swap[which] >= 0).sum()), best_swaps=int((swap[which] == 0).sum()),
                            worst_swaps=int((swap[which] == 2).sum()),
                            within_comparisons=int(within.sum()), within_changes=int((within & changed).sum()),
                            entry_comparisons=int(entering.sum()), entry_changes=int((entering & changed).sum()))
    overall = rows.pop("overall")
    return dict(start=lo, end=hi, overall=overall, worlds=rows)


def behavior(folder, names, train, contests, winners, end, size=20):
    registered = activity(folder)
    windows = {}
    for label, lo, hi in (("late", 150000, 180000), ("first", 150000, 165000), ("last", 165000, 180000)):
        windows[label] = interval(names, train, contests, winners, lo, hi, size)
        for d in WORLDS:
            row = windows[label]["worlds"][d]
            require({k: row[k] for k in ("wins", "active", "contests", "updates", "team")} == registered[label][d],
                    f"Disagreement with registered team selection for {label} {d}")
    stability = {}
    for d in WORLDS:
        a, b = (registered[part][d]["team"] for part in ("first", "last"))
        common = sorted(set(a) & set(b))
        stability[d] = dict(same_leader=a[0] == b[0], same_team=len(common) == 3,
                            common=common, overlap=len(common))
    stages = {key: interval(names, train, contests, winners, lo, hi, size) for key, lo, hi in STAGES if hi <= end}
    return dict(activity=registered, stability=stability, late=windows["late"], stages=stages)


def run(out, cache, corpus, seed, end, ref, size=20):
    folder = out / f"Pages_s{seed}"
    base, cfg, frozen = ref
    names, hashes = plan(seed), initial(seed, cfg, size)
    meta = dict(arm="Pages", seed=seed, base_sha256=base)
    info = read(folder / "info.json")
    expected = dict(**meta, model=cfg, frozen=frozen, per_predictor=WIDTH, episodes=names,
                    initial_hashes=hashes, steps=list(SAVES), batch=1, lr=.00003,
                    period=16, bank=size, active=3, challenger=1)
    for key in expected:
        require(info[key] == expected[key], f"Unexpected {folder.name} {key}")
    train, contests, samples = (trace(folder, key, end) for key in ("training", "contests", "samples"))
    stream = episodes(cache, seed, corpus, names[:end//500])
    selected, prefixes = inputs(folder, stream, contests, samples, end, size)
    winners = decisions(seed, selected, train, contests, end, size)
    metrics(folder, train, names, end, size)
    snapshots(folder, meta, hashes, train["ids"], end, size)
    result = behavior(folder, names, train, contests, winners, end, size)
    result["audit"] = dict(episodes=end//500, updates=len(train["starts"]), contests=len(winners),
                           samples=len(samples["indices"]), calibration=selected.tolist(),
                           input_sha256=prefixes, steps=np.bincount(train["ids"].ravel(), minlength=size).tolist())
    print(folder.name, len(train["starts"]), "updates,", len(winners), "contests,",
          len(samples["indices"]), "sampled contests and all saved clocks verified", flush=True)
    return result


def audit(out, cache, vision, corpus, end, size=20):
    require(end in (180000, 246000), "Unknown audit endpoint")
    ref = source(vision, size)
    rows = {str(s): run(out, cache, corpus, s, end, ref, size) for s in (1, 2)}
    result = dict(end=end, base_sha256=ref[0], seeds=rows)
    path = out / f"activity_{end}.json"
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "cache", "vision", "corpus"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--end", type=int, choices=(180000, 246000), required=True)
    p.add_argument("--size", type=int, choices=(4, 20), default=20)
    torch.set_num_threads(2)
    audit(**vars(p.parse_args()))
