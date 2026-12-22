"""Task 00312. Audit the continuous films, skipped examples and three private writers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import cross_check as cross
import folio_check as F
from folio_check import require
from folio_eval import archive
import handoff_check as H
import packed_check as P
import rates_check as R
import shift_check as C
import spread_check as S
import vectors_check as V
import writer_check as W


ARMS = ("All", "Pure", "Matched")
SAVES = (0, 500, 3000, 6000, 12000, 24000, 48000, 96000)
LAST = (24000, 48000, 96000)
LENGTH, N, SKIP = 3000, 2969, 3


def boards():
    seen = {cross.identity(b) for b in [*C.grids(), *H.boards()]}
    for w, n in (("A", 5720), ("D", 8432)):
        seen.update(cross.identity(S.grid(w, i)) for i in range(n))
    rng = np.random.default_rng(304)
    seen.update(cross.identity(rng.permutation(16).astype(np.uint8)) for _ in range(224))
    for i in range(32):
        b = np.random.default_rng([312, i, 0]).permutation(16).astype(np.uint8)
        key = cross.identity(b)
        require(key not in seen, "Repeated board orbit")
        seen.add(key)
        yield i, b


def film(i, first):
    phase = np.int64(np.random.default_rng([312, i, 1]).integers(7))
    periods = np.random.default_rng([312, i, 8]).integers(8, 17, size=429)
    runs = np.searchsorted(periods.cumsum(), np.arange(429), side="right")
    actions = ((i+runs) % 2).astype(np.uint8)
    pages = [first]
    for act in actions:
        pages.append(cross.NEXT[pages[-1]] if act else np.roll(pages[-1], 1))
    pages = np.stack(pages)
    ix = (phase + np.arange(LENGTH))//7
    labels = np.array([2, 0], np.uint8)[actions[np.maximum(ix-1, 0)]]
    ids = pages[ix]
    frames = C.pixels(ids)
    sha = np.frombuffer(hashlib.sha256(frames).digest(), np.uint8)
    return dict(initial=first, phase=phase, pages=pages, actions=actions, labels=labels, sha256=sha), ids, frames


def assignments(i, scores, mixed):
    # The blind decision gets no information about even the presence of a switch.
    raw = H.decisions(scores, np.zeros(len(scores), int))[1]
    pure, matched = raw.copy(), raw.copy()
    pure[mixed] = SKIP
    rng = np.random.default_rng([312, i, 100])
    matched[rng.choice(len(raw), int(mixed.sum()), replace=False)] = SKIP
    return np.stack((raw, pure, matched))


class ClipBatch:
    """Match the encoder's usual 64 histories × six clips even on a one-clip tail."""
    def __init__(self, model):
        self.model = model

    def codes(self, batch):
        if batch.shape[1] == 4 and len(batch) < 384:
            # A lone clip can select a different CPU convolution implementation.
            extra = batch[:1].expand(384-len(batch), -1, -1, -1)
            return self.model.codes(torch.cat((batch, extra)))[:len(batch)]
        return self.model.codes(batch)


@torch.inference_mode()
def inputs(out, model, parent, full):
    centers = H.centers(parent, full)
    held = {}
    with np.load(parent/"keys.npz") as f, np.load(full/"Guard"/"selection.npz") as ref:
        for w in S.WORLDS:
            keys = f[w]
            S.verify_keys(model, S.visible(w), keys)
            held[w] = (keys @ centers.T).argmax(1).astype(np.uint8)
            np.testing.assert_array_equal(held[w], ref[w+"_route"][-1], strict=True)
    hashes, routes, mixed = [], [], []
    for i, first in boards():
        expected, ids, frames = film(i, first)
        if i == 0:
            opening = frames[:500].copy()
        with np.load(out/"inputs"/f"{i}.npz") as f:
            for k, a in expected.items():
                np.testing.assert_array_equal(a, f[k], strict=True)
            scores = H.cosines(ClipBatch(model), ids, frames, centers)
            np.testing.assert_allclose(scores, f["scores"], atol=1.e-10, rtol=1.e-10, strict=True)
            mask = H.offsets(expected["labels"]) != 0
            writers = assignments(i, scores, mask)
            np.testing.assert_array_equal(writers, assignments(i, f["scores"], mask), strict=True)
            np.testing.assert_array_equal(writers, f["choices"], strict=True)
        hashes.append(expected["sha256"])
        routes.append(writers)
        mixed.append(mask)
    return np.stack(hashes), np.stack(routes, axis=1), np.stack(mixed), opening, held


def starting(base, ids, rate):
    v = np.repeat(base["weights"].numpy()[ids][None], 3, axis=0)
    m = np.repeat(base["moments"].numpy()[:, ids][None], 3, axis=0)
    steps = np.full(3, base["updates"], np.int64)
    with np.load(rate/"96000.npz") as f:
        v[0] = R.state(f, 96000, ids, base)
        m[0], steps[0] = f["moments"], f["step"].item()
    return v, m, steps


def trace(folder, hashes, chosen, source, cfg, name, lr):
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm=folder.name, source=source, seed=312, saves=list(SAVES),
                    base_sha256=F.SHA256, prior_updates=900480, model=cfg, lr=lr,
                    private=15808, shared=2683392, rate=name)
    require(all(info[k] == v for k, v in expected.items()), "Incorrect experiment metadata")
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(f["sha256"], hashes, strict=True)
        np.testing.assert_array_equal(f["chosen"], chosen, strict=True)
        costs = f["losses"]
    require(costs.shape == (32, N, 2) and costs.dtype == np.float32 and np.isfinite(costs).all()
            and (costs[chosen != SKIP] >= 0).all() and (costs[chosen == SKIP] == -1).all(),
            "Invalid losses or skipped update")
    return costs


def clocks(chosen, tick, initial):
    whole, partial = divmod(tick, LENGTH)
    complete = N*whole + max(0, partial-31)
    return initial + np.bincount(chosen.ravel()[:complete], minlength=4)[:3]


def checkpoints(folder, chosen, ids, initial):
    states = {}
    previous = initial
    for t in SAVES:
        with np.load(folder/f"{t}.npz") as f:
            steps = clocks(chosen, t, initial[2])
            previous = states[t] = P.snapshot(f, ids, steps, previous)
    return states


def replay(codec, net, base, ids, initial, movie, choices, costs, split, lr, device="cuda"):
    """Replay consecutive writes to one slot with ordinary per-parameter AdamW.

    A run [a,b) needs exactly frames [a,b+31). Each run starts from that
    slot's previous private values, moments and update clock.
    """
    v, m, steps = (x.copy() for x in initial)
    require(len(choices) == len(movie)-31 and 0 <= split < len(choices), "Invalid replay prefix")
    cuts = np.unique(np.r_[0, H.changes(choices), split, len(choices)])
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        if a == split:
            prefix = (v.copy(), m.copy(), steps.copy())
        j = choices[a]
        if j == SKIP:
            continue
        start = v[j], m[j], steps[j]
        weights, moments, loss = P.replay(codec, net, base, ids, start, movie[a:b+31], lr, device)
        np.testing.assert_array_equal(loss, costs[a:b], strict=True)
        v[j], m[j] = weights, moments
        steps[j] += b-a
    return prefix, (v, m, steps)


def equal_state(first, second):
    for x, y in zip(first, second, strict=True):
        np.testing.assert_array_equal(x, y, strict=True)


def common(out, streams, losses):
    for name in ("0.npz", "test_0.npz"):
        with np.load(out/"All"/name) as ref:
            for arm in ARMS[1:]:
                with np.load(out/arm/name) as f:
                    require(set(f) == set(ref), "Wrong starting archive")
                    for k in ref:
                        np.testing.assert_array_equal(f[k], ref[k], strict=True)
    split = int(np.flatnonzero(streams[0, 0] != streams[1, 0])[0])
    require(0 < split < 469 and streams[1, 0, split] == SKIP, "Wrong first divergence")
    np.testing.assert_array_equal(losses["All"][0, :split], losses["Pure"][0, :split], strict=True)
    return split


def summarize(rows, chosen, mixed):
    require(set(rows) == set(map(str, SAVES)), "Missing evaluation")
    pure, across = (np.bincount(chosen[mask], minlength=4).tolist() for mask in (~mixed, mixed))
    require(sum(pure)+sum(across) == 32*N, "Missing decisions")
    failed = [t for t in SAVES if not rows[str(t)]["passed"]]
    recovery = [t for t in SAVES[1:] if rows[str(t)]["passed"] and t > min(failed, default=SAVES[-1])]
    baseline = rows["0"]["auto"]
    delta = {t: {k: value-baseline[k] for k, value in row["auto"].items()} for t, row in rows.items()}
    return dict(rows=rows, pure=pure, mixed=across, updates=int((chosen != SKIP).sum()),
                sustained=not failed, failed=failed, recovery=recovery, delta=delta,
                mean_joint=sum(rows[str(t)]["auto"]["joint"] for t in LAST)/len(LAST))


def decision(arms, split, name):
    all_rows, pure, matched = (arms[k] for k in ARMS)
    gaps = {k: pure["mean_joint"]-arms[k]["mean_joint"] for k in ("All", "Matched")}
    differences = {str(t): pure["rows"][str(t)]["auto"]["joint"] -
                   all_rows["rows"][str(t)]["auto"]["joint"] for t in LAST}
    require(pure["updates"] == matched["updates"], "Unmatched budgets")
    return dict(arms=arms, rate=name, common_updates=split, first_difference_tick=split+32,
                mean_gaps=gaps, joint_gaps=differences,
                substantial=pure["sustained"] and min(gaps.values()) >= 5,
                satisfactory=all_rows["sustained"] and max(differences.values()) <= 2)


def audit(out, vision, discs, parent, full, rates):
    name, lr = P.rate_choice(json.loads((rates/"summary.json").read_text()))
    base, source = V.original(discs, 960000)
    require(base["updates"] == 900480, "Wrong parent clock")
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    initial = starting(base, ids, rates/name)
    hashes, streams, mixed, opening, held = inputs(out, model, parent, full)
    print("All 32 films, hashes, visual scores, choices and skip masks verified", flush=True)
    snapshots, losses = {}, {}
    for arm, chosen in zip(ARMS, streams, strict=True):
        folder = out/arm
        losses[arm] = trace(folder, hashes, chosen, source, model.cfg, name, lr)
        snapshots[arm] = checkpoints(folder, chosen, ids, initial)
    split = common(out, streams, losses)
    codec, net = V.initial(vision, "cuda")
    prefixes = {}
    for arm, chosen in zip(ARMS, streams, strict=True):
        prefixes[arm], state = replay(codec, net, base, ids, initial, opening, chosen[0, :469],
                                      losses[arm][0, :469], split, lr)
        equal_state(state, snapshots[arm][500])
        print(arm, "500-tick replay matched costs, values, clocks and moments", flush=True)
    equal_state(prefixes["All"], prefixes["Pure"])
    probes, truth = V.probe_inputs(model), W.targets()
    cpu, cache, arms = {}, {}, {}
    for arm, chosen in zip(ARMS, streams, strict=True):
        rows = {}
        for t in SAVES:
            path = out/arm/f"test_{t}.npz"
            data = json.loads(path.with_suffix(".json").read_text())
            P.probe(path, model, probes, base, ids, snapshots[arm][t][0], cpu)
            rows[str(t)] = W.reading(path, data, held, cache, truth)
        arms[arm] = summarize(rows, chosen, mixed)
        print(arm, "recounted all readings, mean joint", arms[arm]["mean_joint"], flush=True)
    result = decision(arms, split, name)
    print({k: v for k, v in result.items() if k != "arms"}, flush=True)
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "parent", "full", "rates"):
        p.add_argument("--"+k, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    audit(**vars(p.parse_args()))
