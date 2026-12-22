"""Task 00319. Verify pure-window corrections and mixed-window changes separately."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import folio_check as F
from folio_check import require
from folio_eval import archive
import handoff_check as H
import packed_check as P
import radius_check as R
import spread_check as S
import transition_check as T
import vectors_check as V
import writer_check as W


ARMS = ("Guard", "Patch", "Radius")
PAIRS = (("Guard", "Patch"), ("Patch", "Radius"), ("Guard", "Radius"))


def assign(scores, radii, labels):
    """Calculate two blind paths in full before using any label to choose between them."""
    policies = R.routes(scores, radii)
    guard, radius = policies[:2]
    offsets = H.offsets(labels)
    require(len(offsets) == len(guard), "Incomplete film")
    patch = guard.copy()
    pure = offsets == 0
    patch[pure] = radius[pure]
    return policies, np.stack((patch, radius)), offsets


def difference(before, after, offsets):
    changed = before != after
    pure = changed & (offsets == 0)
    mixed = changed & (offsets != 0)
    require(changed.any(), "Missing assignment change")
    film, start = map(int, np.argwhere(changed)[0])
    matrix = np.zeros((3, 3), int)
    np.add.at(matrix, (before[changed], after[changed]), 1)
    return dict(total=int(changed.sum()), pure=int(pure.sum()), mixed=int(mixed.sum()),
                by_slot=matrix.tolist(), by_film=changed.sum(1).tolist(),
                by_onset=np.bincount(offsets[mixed], minlength=32)[1:].tolist(),
                common_updates=film*T.N+start, first_difference_tick=film*T.LENGTH+start+32)


def changes(writers, offsets):
    require(all(x.dtype == np.uint8 and x.shape == offsets.shape and (x < 3).all()
                for x in writers.values()), "Skipped or missing assignment")
    rows = {a+"_"+b: difference(writers[a], writers[b], offsets) for a, b in PAIRS}
    require(rows["Guard_Patch"]["pure"] == 777 and rows["Guard_Patch"]["mixed"] == 0,
            "Wrong pure corrections")
    require(rows["Patch_Radius"]["pure"] == 0 and rows["Patch_Radius"]["mixed"] > 0,
            "Unexpected mixed corrections")
    return rows


def inputs(out, parent, full, radius, prior):
    centers, radii = R.calibrate(parent, full)
    held = {}
    with np.load(parent/"keys.npz") as f, np.load(full/"Guard"/"selection.npz") as saved:
        for w in S.WORLDS:
            held[w] = (f[w] @ centers.T).argmax(1).astype(np.uint8)
            np.testing.assert_array_equal(held[w], saved[w+"_route"][-1], strict=True)
    with np.load(radius/"routes.npz") as f:
        np.testing.assert_allclose(f["radius"], radii, atol=1.e-13, rtol=1.e-13, strict=True)
        prior_routes = f["Develop"]
    require(prior_routes.shape == (32, 4, T.N), "Invalid development routes")
    hashes, ids, onsets, movies = [], [], [], {}
    for i, first in T.boards():
        expected, _, frames = T.film(i, first)
        if i in (0, 1):
            movies[i] = frames
        with np.load(prior/"inputs"/f"{i}.npz") as old, np.load(out/"inputs"/f"{i}.npz") as new:
            require(set(old) == set(new) == {*expected, "scores", "choices"}, "Wrong film fields")
            for k, a in expected.items():
                np.testing.assert_array_equal(a, old[k], strict=True)
            for k in (*expected, "scores"):
                np.testing.assert_array_equal(new[k], old[k], strict=True)
            scores = old["scores"]
            policies, pair, relative = assign(scores, radii, expected["labels"])
            np.testing.assert_array_equal(policies, prior_routes[i], strict=True)
            np.testing.assert_array_equal(old["choices"], T.assignments(i, scores, relative > 0), strict=True)
            np.testing.assert_array_equal(policies[0], old["choices"][0], strict=True)
            np.testing.assert_array_equal(new["choices"], pair, strict=True)
        truth = expected["labels"][23:-8]
        pure = relative == 0
        np.testing.assert_array_equal(pair[1, pure], truth[pure], strict=True)
        errors = pure & (policies[0] != truth)
        require((truth[errors] == 2).all() and (policies[0, errors] == 0).all(),
                "Expected only A-to-D errors on pure examples")
        hashes.append(expected["sha256"])
        ids.append(np.vstack((policies[0], pair)))
        onsets.append(relative)
    offsets = np.stack(onsets)
    writers = dict(zip(ARMS, np.stack(ids, axis=1), strict=True))
    return np.stack(hashes), writers, offsets != 0, movies, held, changes(writers, offsets)


def prefixes(folders, costs, states, counts):
    for a, b in PAIRS:
        row = counts[a+"_"+b]
        n = row["common_updates"]
        np.testing.assert_array_equal(costs[a].reshape(-1, 2)[:n], costs[b].reshape(-1, 2)[:n], strict=True)
        for t in T.SAVES:
            if t >= row["first_difference_tick"]:
                break
            T.equal_state(states[a][t], states[b][t])
            with np.load(folders[a]/f"test_{t}.npz") as x, np.load(folders[b]/f"test_{t}.npz") as y:
                require(set(x) == set(y), "Different shared forecasts")
                for key in x:
                    np.testing.assert_array_equal(x[key], y[key], strict=True)


def replay(codec, net, base, ids, states, movies, writers, losses, counts, lr):
    """Check both opening 500-tick runs and both branches of the later pure split."""
    cut = counts["Patch_Radius"]["common_updates"]
    require(0 <= cut < 469 and cut == counts["Guard_Radius"]["common_updates"],
            "Expected first mixed split in the opening replay")
    before = {}
    for arm in ("Patch", "Radius"):
        before[arm], after = T.replay(codec, net, base, ids, states[arm][0], movies[0][:500],
                                      writers[arm][0, :469], losses[arm][0, :469], cut, lr)
        T.equal_state(after, states[arm][500])
    T.equal_state(before["Patch"], before["Radius"])
    # Guard and Patch are identical up to the first pure correction, in film two.
    # Restore the verified 3000-tick state and share the pre-disagreement computations.
    film, j = divmod(counts["Guard_Patch"]["common_updates"], T.N)
    require(film == 1, "Unexpected first pure disagreement")
    prefix, _ = T.replay(codec, net, base, ids, states["Guard"][T.LENGTH], movies[1][:j+32],
                         writers["Guard"][1, :j+1], losses["Guard"][1, :j+1], j, lr)
    T.replay(codec, net, base, ids, prefix, movies[1][j:j+32],
             writers["Patch"][1, j:j+1], losses["Patch"][1, j:j+1], 0, lr)


def summarize(rows, chosen, mixed):
    result = T.summarize(rows, chosen, mixed)
    require(result["updates"] == 95008, "Incomplete shared update budget")
    minima = {}
    for k in ("joint", "D", "A", "Discs", "poison"):
        pct, t = min((rows[str(t)]["auto"][k], t) for t in T.SAVES)
        minima[k] = dict(pct=pct, tick=t)
    return dict(**result, minima=minima)


def decision(arms, counts, rate):
    gaps = {a+"_"+b: arms[b]["mean_joint"]-arms[a]["mean_joint"] for a, b in PAIRS}
    per_tick = {a+"_"+b: {str(t): arms[b]["rows"][str(t)]["auto"]["joint"] -
                           arms[a]["rows"][str(t)]["auto"]["joint"] for t in T.SAVES}
                for a, b in PAIRS}
    gain = gaps["Guard_Radius"]
    return dict(arms=arms, rate=rate, changes=counts, gaps=gaps, joint_gaps=per_tick, gain=gain,
                advance=arms["Radius"]["sustained"] and gain >= 2, harm=gain <= -2,
                unresolved=abs(gain) < 2)


def audit(out, vision, discs, parent, full, rates, radius, prior):
    hashes, writers, mixed, movies, held, counts = inputs(out, parent, full, radius, prior)
    print("Verified all 32 films, reused scores, assignments and corrections", flush=True)
    name, lr = P.rate_choice(json.loads((rates/"summary.json").read_text()))
    base, source = V.original(discs, 960000)
    require(base["updates"] == 900480, "Wrong initial clock")
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    initial = T.starting(base, ids, rates/name)
    folders = dict(Guard=prior/"All", Patch=out/"Patch", Radius=out/"Radius")
    info = json.loads((prior/"All"/"info.json").read_text())
    costs, states = {}, {}
    for arm, folder in folders.items():
        require(json.loads((folder/"info.json").read_text()) == dict(info, arm=folder.name),
                "Training setups differ")
        costs[arm] = T.trace(folder, hashes, writers[arm], source, model.cfg, name, lr)
        states[arm] = T.checkpoints(folder, writers[arm], ids, initial)
    prefixes(folders, costs, states, counts)
    codec, net = V.initial(vision, "cuda")
    replay(codec, net, base, ids, states, movies, writers, costs, counts, lr)
    print("Verified all shared prefixes, opening updates and first differing losses", flush=True)
    probes, truth = V.probe_inputs(model), W.targets()
    cpu, cache, arms = {}, {}, {}
    for arm, folder in folders.items():
        rows = {}
        for t in T.SAVES:
            path = folder/f"test_{t}.npz"
            data = json.loads(path.with_suffix(".json").read_text())
            P.probe(path, model, probes, base, ids, states[arm][t][0], cpu)
            rows[str(t)] = W.reading(path, data, held, cache, truth)
        arms[arm] = summarize(rows, writers[arm], mixed)
        print(arm, "verified readings and late mean", arms[arm]["mean_joint"], flush=True)
    old = json.loads((prior/"summary.json").read_text())["arms"]["All"]
    require(all(arms["Guard"][k] == v for k, v in old.items()), "Prior All summary differs")
    summary = decision(arms, counts, name)
    print("Gaps, advance and harm", summary["gaps"], summary["advance"], summary["harm"], flush=True)
    archive(out/"summary.json", summary, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "parent", "full", "rates", "radius", "prior"):
        p.add_argument("--"+k, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    audit(**vars(p.parse_args()))
