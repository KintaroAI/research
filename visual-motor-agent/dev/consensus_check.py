"""Task 00318. Rebuild vote evidence, audit packed training and recount all open forecasts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import assignment_check as A
import envelope_check as E
import familiarity_check as H
import folio_check as F
from folio_check import require
from folio_eval import archive
import packed_check as P
import spread_check as S
import vectors_check as V
import writer_check as W


ARMS = ("Single", "Seven")
UPDATES = 463


def schedule(different):
    checkpoints = {0, 349500, 350000}  # Includes the two extra readings of task 00306.
    for start, end in zip(A.OPENINGS, A.ENDS, strict=True):
        for delta in (500, 3000, 6000, 12000, 24000, 48000, 96000, 120000, 192000, 216000, 240000):
            if start+delta <= end:
                checkpoints.add(start+delta)
    require(tuple(sorted(checkpoints)) == W.SAVES, "Changed reference schedule")
    for i in different:
        checkpoints.update((500*int(i), 500*(int(i)+1)))
    return tuple(sorted(checkpoints))


def histories(tape):
    frames = np.load(tape, mmap_mode="r")
    require(frames.shape == (720000, 64, 64) and frames.dtype == np.uint8
            and hashlib.sha256(frames).hexdigest() == S.TAPE, "Wrong motion tape")
    # Two overlapping 24-frame slices give exactly the 38 observed frames.
    first = S.histories(frames, np.zeros(1632, int))
    later = S.histories(frames, np.full(1632, 14))
    np.testing.assert_array_equal(first[:, 14:], later[:, :10], strict=True)
    return np.concatenate((first, later[:, 10:]), axis=1)


def probe(model, batch):
    """Eight independent clip encodings. Only six clips enter the frozen predictor."""
    require(batch.shape[1] == 32, "Expected 24 conditioning and eight comparison frames")
    z = model.codes(batch)
    prefix = z[:, :6].contiguous()
    y = prefix[:, -1:] + model.predictor.ahead_block(prefix)
    require(y.shape == z[:, 6:].shape, "Bad forecast shape")
    latent = (z[:, 6:]-y).flatten(1).square().mean(1)
    pixels = (batch[:, 24:].float()/255-model.paint(y)).flatten(1).square().mean(1)
    return prefix, torch.column_stack((latent, pixels)).numpy()


def verify(model, frames, keys, loss):
    require(frames.shape == (len(keys), 38, 64, 64) and frames.dtype == np.uint8, "Wrong histories")
    require(loss.shape == (len(keys), 7, 2) and loss.dtype == np.float32
            and np.isfinite(loss).all() and (loss >= 0).all(), "Invalid vote losses")
    for offset in range(7):
        for i in range(0, len(keys), 64):
            s = slice(i, i+64)
            prefix, errors = probe(model, torch.from_numpy(frames[s, offset:offset+32]))
            if offset == 0:
                np.testing.assert_allclose(S.lag(prefix.numpy()), keys[s], atol=1.e-11, rtol=1.e-11,
                                           strict=True)
            np.testing.assert_array_equal(errors, loss[s, offset], strict=True)
        print("Verified frozen vote offset", offset, flush=True)


def flags(loss, threshold):
    cost = loss[:, :, 0] + loss[:, :, 1]
    require(cost.shape == (len(loss), 7) and np.isfinite(cost).all(), "Wrong seven costs")
    votes = cost > threshold
    majority = np.sort(cost, axis=1)[:, 3] > threshold
    return votes, np.stack((votes[:, 0], majority))


def select(features, cases, marks, saves):
    ends = {t//500 for t in saves if t}
    chosen, records = H.replay(features, marks, ends)
    require(len(records) == len(saves)-1, "Incomplete assignment schedule")
    sums = np.stack([np.zeros_like(records[0][0]), *(r[0] for r in records)])
    counts = np.stack([np.zeros(3, np.int64), *(r[1] for r in records)])
    record = dict(chosen=chosen, sums=sums, counts=counts)
    for w, keys in cases.items():
        # No previous writer and no unfamiliarity flag are used at test.
        ids = S.classify(keys, sums)
        require(not ids[0].any(), "Before recruitment, slot zero is required")
        record[w+"_route"] = ids
    return record


def compare(window, frames, loss, saves, single):
    hashes = np.stack([np.frombuffer(hashlib.sha256(x).digest(), np.uint8) for x in frames[:, :32]])
    with np.load(window/"timing.npz") as f:
        np.testing.assert_array_equal(hashes, f["sha256"][0], strict=True)
        np.testing.assert_array_equal(loss[:, 0], f["loss"][0, :, 2], strict=True)
    visits = [saves.index(t) for t in A.ENDS]
    with np.load(window/"routes.npz") as f:
        np.testing.assert_array_equal(single["chosen"], f["chosen"][0, 0, 2], strict=True)
        for w in S.WORLDS:
            np.testing.assert_array_equal(single[w+"_route"][visits], f[w][0, 0, 2], strict=True)


@torch.inference_mode()
def inputs(out, vision, discs, parent, tape, cal, window):
    record = E.training(discs)
    require(record == json.loads((cal/"bounds.json").read_text()), "Wrong calibration")
    threshold = record["thresholds"]["Maximum"]
    old = E.archived(parent/"keys.npz", E.KEYS)
    require(not old["offset"][0].any(), "Expected aligned histories")
    features, cases = old["features"][0], {w: old[w] for w in S.WORLDS}
    frames = histories(tape)
    model = H.load(vision, discs)
    with np.load(out/"votes.npz") as f:
        data = dict(f)
    loss = data["loss"]
    verify(model, frames, features, loss)
    for w in S.WORLDS:
        S.verify_keys(model, S.visible(w), cases[w])
    votes, marks = flags(loss, threshold)
    ids = np.stack([H.replay(features, x, {len(features)})[0] for x in marks])
    different = np.flatnonzero(ids[0] != ids[1])
    saves = schedule(different)
    checks = dict(votes=votes, flags=marks, chosen=ids, different=different, saves=np.array(saves))
    selections = {}
    for i, arm in enumerate(ARMS):
        selected = selections[arm] = select(features, cases, marks[i], saves)
        np.testing.assert_array_equal(ids[i], selected["chosen"], strict=True)
        checks.update({arm+"_"+k: a for k, a in selected.items()})
    require(set(data) == {"loss", *checks}, "Unexpected vote archive")
    for name, expected in checks.items():
        np.testing.assert_array_equal(data[name], expected, strict=True, err_msg=name)
    compare(window, frames, loss, saves, selections["Single"])
    print("Verified aligned Single, all assignments and readings. Differing episodes",
          different.tolist(), flush=True)
    return saves, different.tolist(), selections, frames


def training(folder, source, cfg, name, lr, hashes, selected, saves):
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm=folder.name, source=source, seed=1, prior_updates=900480, saves=list(saves),
                    visits=[[w, a, b-a] for w, a, b in S.BLOCKS], base_sha256=F.SHA256,
                    frames_sha256=S.TAPE, model=cfg, rate=name, lr=lr, private=15808,
                    shared=2683392, updates_per_episode=UPDATES)
    require(all(info[k] == v for k, v in expected.items()), "Wrong packed training metadata")
    with np.load(folder/"selection.npz") as f:
        require(set(f) == set(selected), "Unexpected writer state")
        for k, a in selected.items():
            np.testing.assert_array_equal(f[k], a, strict=True)
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(f["sha256"], hashes, strict=True)
        np.testing.assert_array_equal(f["chosen"], selected["chosen"], strict=True)
        losses = f["losses"]
    require(losses.shape == (1632, UPDATES, 2) and losses.dtype == np.float32
            and np.isfinite(losses).all() and (losses >= 0).all(), "Invalid training losses")
    return losses


def states(folder, initial, ids, chosen, saves):
    prior = initial["updates"]
    require(prior == 900480, "Wrong inherited clock")
    source = [np.repeat(initial[k].numpy()[..., ids][None], 3, axis=0) for k in ("weights", "moments")]
    previous = (*source, np.full(3, prior, np.int64))
    records = {}
    for t in saves:
        clocks = prior+UPDATES*np.bincount(chosen[:t//500], minlength=3)
        with np.load(folder/f"{t}.npz") as f:
            previous = records[t] = P.snapshot(f, ids, clocks, previous)
    return records


def prefix(out, losses, selections, snapshots, different, saves):
    left, right = ARMS
    a, b = (selections[k] for k in ARMS)
    actual = np.flatnonzero(a["chosen"] != b["chosen"]).tolist()
    require(actual and actual == different, "Missing or wrong disagreements")
    stop = different[0]
    np.testing.assert_array_equal(losses[left][:stop], losses[right][:stop], strict=True)
    for i, t in enumerate(saves):
        if t > stop*500:
            break
        for k in a:
            if k != "chosen":
                np.testing.assert_array_equal(a[k][i], b[k][i], strict=True)
        for x, y in zip(snapshots[left][t], snapshots[right][t], strict=True):
            np.testing.assert_array_equal(x, y, strict=True)
        with np.load(out/left/f"test_{t}.npz") as f, np.load(out/right/f"test_{t}.npz") as g:
            require(set(f) == set(g), "Different forecast archives")
            for k in f:
                np.testing.assert_array_equal(f[k], g[k], strict=True)


def dispute(codec, net, base, ids, snapshots, chosen, losses, lr, episode, i):
    """The first update starts at zero-based frame 6. Do not replay the six skipped windows."""
    k = chosen[i]
    before, after = snapshots[500*i], snapshots[500*(i+1)]
    start = tuple(v[k] for v in before)
    v, m, loss = P.replay(codec, net, base, ids, start, episode[6:], lr)
    np.testing.assert_array_equal(loss, losses[i], strict=True)
    np.testing.assert_array_equal(v, after[0][k], strict=True)
    np.testing.assert_array_equal(m, after[1][k], strict=True)
    require(after[2][k] == start[2]+UPDATES, "Wrong replay clock")


def readings(folder, saves, witnesses, selected, cache, truth, probe):
    rows = {}
    for i, tick in enumerate(saves):
        path = folder/f"test_{tick}.npz"
        data = json.loads(path.with_suffix(".json").read_text())
        if tick in witnesses:
            probe(path, tick)
        key = {w: selected[w+"_route"][i] for w in S.WORLDS}
        r = W.reading(path, data, key, cache, truth)
        rows[str(tick)] = dict(auto=r["suffix"], choices=r["suffix_choices"],
                               passed=A.joint_scores.passes(data["Auto"]), key=r["auto"],
                               key_choices=r["choices"], key_passed=r["passed"],
                               forced=r["forced"], informed=r["informed"])
    return rows


def summarize(rows, chosen, saves, different):
    require(set(rows) == set(map(str, saves)), "Missing evaluation")
    visits, writer = W.writer_stats(chosen)
    required = [t for t in saves if t >= 24000]
    passed = [t for t in saves if rows[str(t)]["passed"]]
    failed = [t for t in required if t not in passed]
    worst = {}
    for k in ("A", "joint", "D", "Discs", "poison"):
        pct, tick = min((rows[str(t)]["auto"][k], t) for t in required)
        worst[k] = dict(pct=pct, tick=tick)
    ends = [rows[str(t)]["auto"]["joint"] for t in A.ENDS]
    slot = writer["D_slot"]
    d = {t: rows[str(t)]["forced"][slot]["D"] for t in saves}
    collisions = []
    for i in different:
        t = 500*i
        collisions.append(dict(episode=i, writer=int(chosen[i]), before=d[t], after=d[t+500],
                               drop=d[t]-d[t+500]))
    interval = [t for t in saves if A.ENDS[1] <= t <= A.ENDS[2]]
    low, time = min((d[t], t) for t in interval)
    during = dict(before=d[A.ENDS[1]], end=d[A.ENDS[2]], low=low, tick=time)
    return dict(rows=rows, visits=visits, writer=writer, first_pass=passed[0] if passed else None,
                worst=worst, ends=ends, mean_joint=sum(ends)/4, collisions=collisions, during_A=during,
                failed=failed, sustained=not failed, all_ends=all(t in passed for t in A.ENDS))


def decision(arms, different, rate):
    single, seven = (arms[k] for k in ARMS)
    gain = seven["worst"]["joint"]["pct"]-single["worst"]["joint"]["pct"]
    return dict(arms=arms, different=different, rate=rate, gain=gain, material=gain >= 5,
                both=single["sustained"] and seven["sustained"],
                advance=seven["sustained"] and gain >= 5, updates=1632*UPDATES,
                skipped=1632*(469-UPDATES), extra_probes=1632*6)


def audit(out, vision, discs, parent, tape, cal, window, rates, inputs_only=False):
    saves, different, selections, frames = inputs(out, vision, discs, parent, tape, cal, window)
    if inputs_only:
        return
    require(different, "Identical writers. Stop at the assignment comparison.")
    name, lr = P.rate_choice(json.loads((rates/"summary.json").read_text()))
    base, source = V.original(discs, 960000)
    codec, net = V.initial(vision, "cuda")
    ids = V.expected("Vectors", net)
    require(ids.shape == (15808,), "Wrong private mask")
    with np.load(rates/name/"0.npz") as f:
        P.R.state(f, 0, ids, base)
    hashes, episodes = A.stream(tape, saves)
    for tick, episode in episodes.items():
        np.testing.assert_array_equal(frames[tick//500], episode[:38], strict=True)
    del frames
    losses, snapshots = {}, {}
    for arm in ARMS:
        selected, folder = selections[arm], out/arm
        losses[arm] = training(folder, source, codec.cfg, name, lr, hashes, selected, saves)
        snapshots[arm] = states(folder, base, ids, selected["chosen"], saves)
        i = different[0]
        dispute(codec, net, base, ids, snapshots[arm], selected["chosen"], losses[arm], lr,
                episodes[500*i], i)
        print(arm, "checked clocks, private states and 463 disputed updates", flush=True)
    prefix(out, losses, selections, snapshots, different, saves)
    witnesses = {0, *A.ENDS, *(500*(i+j) for i in different for j in (0, 1))}
    model = F.initial(vision)
    examples, truth = V.probe_inputs(model), W.targets()
    cache, cpu, arms = {}, {}, {}
    for arm in ARMS:
        def probe(path, t):
            P.probe(path, model, examples, base, ids, snapshots[arm][t][0], cpu)
        selected = selections[arm]
        rows = readings(out/arm, saves, witnesses, selected, cache, truth, probe)
        result = arms[arm] = summarize(rows, selected["chosen"], saves, different)
        print(arm, "worst joint and sustained", result["worst"]["joint"], result["sustained"], flush=True)
    summary = decision(arms, different, name)
    print("Worst joint gain and advance", summary["gain"], summary["advance"], flush=True)
    archive(out/"summary.json", summary, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "parent", "tape", "cal", "window"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--rates", type=Path)
    p.add_argument("--inputs-only", action="store_true")
    args = p.parse_args()
    if not args.inputs_only and args.rates is None:
        p.error("Full verification requires --rates")
    torch.use_deterministic_algorithms(True)
    audit(**vars(args))
