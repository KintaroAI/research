"""Task 00304. CPU reconstruction of the teaching stream, key sums, routes and scores."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import cadence_tape
import cross_check as cross
import folio_check as F
import shift_check as C
from alignment_check import near_frames
from folio_check import require
from world import make_config, make_world


TIMES = (24, 96, 336)
METHODS = ("Lag", "Static", "Scrambled")
WORLDS = ("A", "D", "Discs")


def calibration():
    rng = np.random.default_rng(304)
    boards = np.array([rng.permutation(16) for _ in range(224)], np.uint8)
    known = list(C.grids())
    for seed, indices in ((241, range(0, 1920, 2)), (241, range(1920, 2400)), (255, range(672))):
        known.extend(np.random.default_rng([seed, 1, i]).permutation(16).astype(np.uint8)
                     for i in indices)
    require(len(set(map(cross.identity, [*known, *boards]))) == 2464, "Board orbit collision")
    inputs = []
    for rule, group in zip(("A", "D"), np.split(boards, 2), strict=True):
        past = [cross.pages(rule, b)[(np.arange(-23, 1) + i % 7)//7] for i, b in enumerate(group)]
        inputs.append(C.pixels(np.stack(past)))
    env = make_world(1, make_config(cadence_tape.environments()["discs"], auto_reset=True), seed=2)
    obs, action = env.observe(), np.zeros((1, 3))
    discs = np.empty((112, 24, 64, 64), np.uint8)
    for episode in discs:
        for t in range(500):
            if 200 <= t < 224:
                episode[t-200] = obs["image"][0, :, :, 0]
            obs = env.step(action)[0]
    order = rng.permutation(336)
    return np.concatenate([*inputs, discs])[order], order


def visible(world):
    if world != "Discs":
        return C.pixels(cross.letters(world)[0].reshape(-1, 24, 16))
    movies = []
    for exam in cross.recordings():
        e, t = exam.regular()
        movies.append(exam.frames[e[:, None], t[:, None] + np.arange(-23, 1)])
    return np.concatenate(movies)


def features(z, permutation):
    """Group by channel, then sum over matching sites with an explicit time offset."""
    x = z.astype(float).swapaxes(1, 2).reshape(len(z), 64, 6, 16)
    x -= x.mean((2, 3), keepdims=True)
    scrambled = np.take_along_axis(x, permutation[:, None, :, None], axis=2)

    def pair(v, lag):
        a, b = v[:, :, :6-lag], v[:, :, lag:]
        products = np.einsum("ncts,ndts->ncd", a, b).reshape(len(z), -1)
        norm = np.sqrt((products**2).sum(1, keepdims=True))
        require(np.isfinite(norm).all() and (norm > 0).all(), "Degenerate key")
        return products / norm

    return np.stack([pair(x, 1), pair(x, 0), pair(scrambled, 1)], axis=1)


def encode(model, images, rng):
    blocks = []
    for start in range(0, len(images), 64):
        z = model.codes(torch.from_numpy(images[start:start+64])).numpy()
        blocks.append(features(z, np.stack([rng.permutation(6) for _ in z])))
    return np.concatenate(blocks)


def centroids(keys, choices, times):
    """Sum the members of each prefix directly, independent of the running update."""
    return np.stack([np.stack([keys[:t][choices[:t] == j].sum(0) for j in range(3)], axis=1)
                     for t in times])


def route(sums, keys):
    norms = np.sqrt((sums*sums).sum(-1))
    require(np.isfinite(norms).all() and (norms.max(-1) > 0).all(), "No usable copy")
    unit = sums / np.where(norms > 0, norms, 1)[..., None]
    scores = np.einsum("tmcd,nmd->tmcn", unit, keys)
    scores[norms == 0] = -np.inf
    return scores.argmax(axis=2).astype(np.uint8)


def replay(model, weights, images, full=False):
    """No suffix frames enter the Transformer that produces the teaching decision."""
    x = torch.from_numpy(images)
    prefix = model.codes(x[:, :16])
    observed = model.codes(x[:, 16:])
    costs, frames = [], []
    for w in weights:
        torch.nn.utils.vector_to_parameters(torch.from_numpy(w), model.predictor.parameters())
        latent = prefix[:, -1:] + model.predictor.ahead_block(prefix)
        a = (latent - observed).double().square().flatten(1).mean(1)
        b = (model.paint(latent).double() - x[:, 16:].double()/255).square().flatten(1).mean(1)
        costs.append(np.column_stack((a, b)))
        if full:
            codes = torch.cat([prefix, observed], dim=1)
            y = model.paint(codes[:, -1:] + model.predictor.ahead_block(codes))
            frames.append((y*255).round().clamp(0, 255).byte().numpy())
    return np.stack(costs, axis=1), np.asarray(frames)


def winners(loss):
    require(loss.ndim == 3 and loss.shape[1:] == (3, 2) and loss.dtype == np.float32
            and np.isfinite(loss).all() and (loss >= 0).all(), "Invalid observed errors")
    return loss.sum(-1).argmin(1).astype(np.uint8)


def parent_read(model, weights, f, world, x):
    loss, images, sample = (f[world+k] for k in ("_loss", "_pixels", "_sample"))
    choice = winners(loss.swapaxes(0, 1))
    np.testing.assert_array_equal(choice, f[world+"_choice"], strict=True)
    require(images.shape == (3, len(x), 64, 64) and images.dtype == np.uint8, "Bad parent pixels")
    horizon = 7 if world == "Discs" else 6
    examples = [0] if world == "Discs" else [0, 384]
    np.testing.assert_array_equal(images[:, examples], sample[:, :, horizon], strict=True)
    rest = np.setdiff1d(np.arange(len(x)), examples)
    rows = np.r_[examples, rest[np.linspace(0, len(rest)-1, 64-len(examples), dtype=int)]]
    costs, movies = replay(model, weights, x[rows], True)
    # vm-00281 used a different GPU backend. Still require every sampled winner.
    stored = loss[:, rows].swapaxes(0, 1)
    np.testing.assert_allclose(costs, stored, atol=1.e-4, rtol=1.e-4)
    print(world, "maximum sampled parent cost difference", float(abs(costs-stored).max()), flush=True)
    np.testing.assert_array_equal(costs.sum(-1).argmin(1), choice[rows])
    near_frames(movies[:, :len(examples)], sample)
    near_frames(movies[:, :, horizon], images[:, rows])
    if world != "Discs":
        cells = np.broadcast_to(np.arange(16), (3*896, 1, 16))
        decoded = F.read_pixels(images.reshape(-1, 1, 64, 64), cells)
        images = tuple(a.reshape(3, 896, 16) for a in decoded)
    return choice, images


def verify_scores(row, choices, reference, forecasts):
    truth, hits, pct = {}, {}, {}
    for w in WORLDS:
        ids = choices[w]
        require(row["choice"][w] == np.bincount(ids, minlength=3).tolist()
                and row["agree"][w] == int((ids == reference[w]).sum()), "Wrong routing totals")
        if w == "Discs":
            cross.check_metric(forecasts[w][ids, np.arange(1024)], row[w])
            for key, thing in (("Discs", "food"), ("poison", "poison")):
                require(row[w][thing]["n"] == 2048, "Wrong Discs denominator")
                pct[key] = 100*row[w][thing]["hits"]/2048
            continue
        guess, clear = (v[ids, np.arange(896)].reshape(7, 128, 16) for v in forecasts[w])
        _, future, last, _, other = cross.letters(w)
        truth[w] = C.IDS[future[:, :, 6]]
        require(row[w] == C.counts(truth[w], guess, clear, C.IDS[last], C.IDS[other]),
                f"Wrong {w} counts")
        hit = guess == truth[w]
        hits[w] = [(hit, hit & clear)]
        pct[w] = 100*int(hit.sum())/14336
    pairs = cross.paired(hits, truth, 0)
    require(row["pairs"] == pairs and pairs["disagree"]["total"] == 13349, "Wrong paired scores")
    pct["joint"] = 100*pairs["disagree"]["both"]/13349
    require(row["pct"] == pct, "Wrong percentages")


def decisions(ref, lag, static, scrambled):
    useful = all(lag[k] >= max(floor, ref[k]-2)
                 for k, floor in (("joint", 60), ("D", 80), ("Discs", 45)))
    return useful, lag["joint"] >= 10 + max(static["joint"], scrambled["joint"])


@torch.inference_mode()
def check(out, parent, vision):
    torch.use_deterministic_algorithms(True)
    model = F.initial(vision)
    folder = parent/"Three"
    path = folder/"816000.npz"
    require(hashlib.sha256(path.read_bytes()).hexdigest() ==
            "f5d260fb88495e8e12d2ca3146814fb2f9b14beb11c2a6f19833742158e5adc8", "Changed model")
    with np.load(path) as f:
        weights = f["weights"]
    summary = json.loads((out/"summary.json").read_text())
    with np.load(out/"keys.npz") as f:
        data = dict(f)
    x, order = calibration()
    np.testing.assert_array_equal(order, data["order"], strict=True)
    used = {F.digest(h) for h in x}
    require(len(used) == 336, "Repeated teaching input")
    costs = np.concatenate([replay(model, weights, x[i:i+64])[0] for i in range(0, 336, 64)])
    np.testing.assert_allclose(costs, data["loss"], rtol=1.e-5, atol=1.e-6)
    teacher = winners(data["loss"])
    np.testing.assert_array_equal(teacher, data["teacher"], strict=True)
    np.testing.assert_array_equal(teacher, costs.sum(-1).argmin(1))
    rng = np.random.default_rng(305)
    sums = centroids(encode(model, x, rng), teacher, TIMES)
    np.testing.assert_allclose(sums, data["sums"], rtol=1.e-11, atol=1.e-11, strict=True)
    print("336 fresh teacher decisions and all prefix sums verified", flush=True)
    reference, forecasts, routes = {}, {}, {}
    with np.load(folder/"test_816000.npz") as f:
        for w in WORLDS:
            x = visible(w)
            require(all(F.digest(h) not in used for h in x), "Calibration/test overlap")
            reference[w], forecasts[w] = parent_read(model, weights, f, w, x)
            routes[w] = route(sums, encode(model, x, rng))
            np.testing.assert_array_equal(routes[w], data[w+"_route"], strict=True)
            print(w, "parent samples and all choices verified", flush=True)
    baseline = summary["reference"]
    recorded = json.loads((folder/"test_816000.json").read_text())["Auto"]
    require(all(baseline[k] == v for k, v in recorded.items()), "Parent scores changed")
    verify_scores(baseline, reference, reference, forecasts)
    for i, t in enumerate(TIMES):
        rows = summary["results"][str(t)]
        for j, name in enumerate(METHODS):
            verify_scores(rows[name], {w: routes[w][i, j] for w in WORLDS}, reference, forecasts)
    useful, order = decisions(baseline["pct"], *(rows[k]["pct"] for k in METHODS))
    require(summary["useful"] is useful and summary["order"] is order, "Wrong decision")
    print("Verified A, D, joint, food, poison, agreement and both decisions", useful, order)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "vision"):
        p.add_argument("--"+name, type=Path, required=True)
    check(**vars(p.parse_args()))
