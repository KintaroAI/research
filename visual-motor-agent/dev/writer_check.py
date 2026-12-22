"""Task 00306. Rebuild both writers, replay the split, and recount every open reading."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import assignment_check as A
import cross_check as cross
import cross_discs
import folio_check as F
from folio_check import require
from folio_eval import archive
import shift_check as C
import spread_check as S
from writer_train import ARMS, SAVES


BEFORE, AFTER = 349500, 350000
FULL = (0, 96000, 336000, BEFORE, AFTER, 576000, 816000)


@torch.inference_mode()
def inputs(parent, vision, tape):
    model = F.initial(vision)
    frames = np.load(tape, mmap_mode="r", allow_pickle=False)
    with np.load(parent/"keys.npz") as f:
        np.testing.assert_array_equal(f["offset"][0], np.zeros(1632, np.uint8), strict=True)
        keys = f["features"][0]
        held = {w: f[w] for w in S.WORLDS}
    S.verify_keys(model, S.histories(frames, np.zeros(1632, int)), keys)
    for w in S.WORLDS:
        S.verify_keys(model, S.visible(w), held[w])
    with np.load(parent/"routes.npz") as f:
        return keys, held, f["chosen"][0, 0, 2]


def writer(key, sums, counts, previous, guard):
    j = S.choose(key, sums, counts, "Spread")
    if guard and previous is not None and previous != j and counts[j]:
        def cosine(i):
            return np.dot(key, sums[i])/np.linalg.norm(sums[i])
        if cosine(j)-cosine(previous) <= .05:
            return previous
    return j


def replay(keys, arm, saves):
    chosen = np.empty(len(keys), np.uint8)
    sums, counts = np.zeros((3, keys.shape[1]), float), np.zeros(3, np.int64)
    totals, sizes = [sums.copy()], [counts.copy()]
    for i, key in enumerate(keys):
        previous = chosen[i-1] if i else None
        j = writer(key, sums, counts, previous, arm == "Guard")
        chosen[i] = j
        sums[j] += key
        counts[j] += 1
        if (i+1)*500 in saves:
            totals.append(sums.copy())
            sizes.append(counts.copy())
    return chosen, np.stack(totals), np.stack(sizes)


def deploy(keys, totals, sizes):
    # Independent test rows may select an empty slot. No writer memory or updates.
    return np.array([[S.choose(x, sums, counts, "Spread") for x in keys]
                     for sums, counts in zip(totals, sizes, strict=True)], np.uint8)


def selection(folder, keys, held, reference):
    chosen, sums, counts = replay(keys, folder.name, SAVES)
    if folder.name == "Spread":
        np.testing.assert_array_equal(chosen, reference, strict=True)
    routes = {}
    with np.load(folder/"selection.npz") as f:
        for k, x in (("chosen", chosen), ("sums", sums), ("counts", counts)):
            np.testing.assert_array_equal(f[k], x, strict=True)
        for w in S.WORLDS:
            routes[w] = deploy(held[w], sums, counts)
            np.testing.assert_array_equal(f[w+"_route"], routes[w], strict=True)
    return chosen, routes


def training(folder, hashes, chosen, source):
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm=folder.name, seed=1, saves=list(SAVES), source=source, lr=3.e-5,
                    visits=[[w, start, stop-start] for w, start, stop in S.BLOCKS],
                    base_sha256=F.SHA256, frames_sha256=S.TAPE, prior_updates=900480)
    require(all(info[k] == v for k, v in expected.items()), "Wrong experiment metadata")
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(f["sha256"], hashes, strict=True)
        np.testing.assert_array_equal(f["chosen"], chosen, strict=True)
        losses = f["losses"]
    require(losses.shape == (1632, 469, 2) and losses.dtype == np.float32
            and np.isfinite(losses).all() and (losses >= 0).all(), "Invalid update losses")
    return chosen, None, losses


def prefix(out, logs, saves=SAVES):
    a, b = (logs[k] for k in ARMS)
    different = np.flatnonzero(a[0] != b[0]).tolist()
    require(different and 500*different[0] == BEFORE, "Wrong first divergence")
    np.testing.assert_array_equal(a[2][:different[0]], b[2][:different[0]], strict=True)
    for t in saves:
        if t > BEFORE:
            break
        for name in (f"{t}.npz", f"test_{t}.npz"):
            with np.load(out/"Spread"/name) as x, np.load(out/"Guard"/name) as y:
                require(set(x.files) == set(y.files), "Different checkpoint contents")
                for k in x.files:
                    np.testing.assert_array_equal(x[k], y[k], strict=True)
    return different


def collision(folder, codec, net, episode, log):
    """Replay the whole disputed episode from the pre-update moments and exact clock."""
    last = None
    for t in FULL:
        with np.load(folder/f"{t}.npz") as f:
            m, steps = f["moments"], f["steps"]
            require(m.shape == (3, 2, 2699200) and m.dtype == np.float32
                    and np.isfinite(m).all() and (m[:, 1] >= 0).all(), "Invalid AdamW moments")
            if last is not None:
                idle = last[0] == steps
                np.testing.assert_array_equal(m[idle], last[1][idle], strict=True)
            last = steps, m
            if t == BEFORE:
                i = t//500
                j = log[0][i]
                expected = f["weights"]
                expected[j] = A.replay(codec, net, episode, expected[j], m[j], steps[j], log[2][i])
            if t == AFTER:
                np.testing.assert_array_equal(f["weights"], expected, strict=True)


def writer_stats(chosen):
    visits = []
    for start, end in zip(A.OPENINGS, A.ENDS, strict=True):
        ids = chosen[start//500:end//500]
        visits.append(dict(start=start, end=end, episodes=np.bincount(ids, minlength=3).tolist(),
                           switches=int(np.count_nonzero(ids[1:] != ids[:-1]))))
    labels = np.repeat([1, 2, 0, 1], [192, 480, 480, 480])
    mapping, correct, longest = S.assignment(labels, chosen)
    require(mapping[1] == 0 and (chosen[labels == 1] == 0).all(), "Forced D is not slot zero")
    return visits, dict(mapping=mapping, correct=correct, longest=longest, D_slot=0)


def decode(w, pixels, cache):
    """Count each distinct predictor output once. Route the per-image answers below."""
    key = w, hashlib.sha256(pixels).digest()
    if key not in cache:
        if w == "Discs":
            raw = cross_discs.read(np.arange(1024), pixels)
            cache[key] = {k: np.column_stack([v[x] for x in ("n", "hits", "misses")])
                          for k, v in raw.items()}
        else:
            cells = np.broadcast_to(np.arange(16), (896, 1, 16))
            cache[key] = tuple(x[:, 0] for x in F.read_pixels(pixels[:, None], cells))
    return cache[key]


def motion(data, ids, row):
    for kind in ("food", "poison"):
        selected = np.stack([v[kind] for v in data])[ids, np.arange(1024)]
        for record, counts in zip(cross_discs.OPEN, np.split(selected, 4), strict=True):
            n, hit, miss = counts.sum(0)
            entry = row[kind]["recordings"][str(record)]
            require(entry == dict(n=n, hits=hit, misses=miss, held=hit/n, lost=miss/n),
                    "Wrong per-recording motion score")
        n, hit, miss = selected.sum(0)
        require(n == 2048 and all(row[kind][k] == v for k, v in
                dict(n=n, hits=hit, misses=miss, held=hit/n, lost=miss/n).items()), "Motion totals")


def recount(row, ids, decoded, targets):
    truth, hits = {}, {}
    for w in S.WORLDS:
        require(row["choice"][w] == np.bincount(ids[w], minlength=3).tolist(), "Wrong test choices")
        if w == "Discs":
            motion(decoded[w], ids[w], row[w])
            continue
        guess, clear = (np.stack(v)[ids[w], np.arange(896)].reshape(7, 128, 16)
                        for v in zip(*decoded[w], strict=True))
        truth[w], last, opposite = targets[w]
        require(row[w] == C.counts(truth[w], guess, clear, last, opposite), "Letter scores")
        hit = guess == truth[w]
        hits[w] = [(hit, hit & clear)]
    pairs = cross.paired(hits, truth, 0)
    require(row["pairs"] == pairs and pairs["disagree"]["total"] == 13349, "Joint counts")
    pct = dict(A=100*row["A"]["correct"]/14336, D=100*row["D"]["correct"]/14336,
               joint=100*pairs["disagree"]["both"]/13349,
               Discs=100*row["Discs"]["food"]["hits"]/2048,
               poison=100*row["Discs"]["poison"]["hits"]/2048)
    require(row["pct"] == pct, "Incorrect percentages")


def targets():
    result = {}
    for w in ("A", "D"):
        _, future, last, _, other = cross.letters(w)
        result[w] = C.IDS[future[:, :, 6]], C.IDS[last], C.IDS[other]
    return result


def reading(path, rows, key, cache, truth):
    A.verify_reading(path, 3, rows, False)
    decoded, suffix = {}, {}
    with np.load(path) as f:
        for w, n in zip(S.WORLDS, S.SIZES, strict=True):
            cost, images, sample = (f[w+k] for k in ("_loss", "_pixels", "_sample"))
            require(cost.dtype == np.float32 and (cost >= 0).all() and
                    images.dtype == np.uint8 and images.shape == (3, n, 64, 64), "Bad forecasts")
            suffix[w] = cost.sum(-1).argmin(0).astype(np.uint8)
            np.testing.assert_array_equal(f[w+"_choice"], suffix[w], strict=True)
            shown, h = ([0], 7) if w == "Discs" else ([0, 384], 6)
            require(sample.shape == (3, len(shown), 8, 64, 64), "Sample layout")
            np.testing.assert_array_equal(sample[:, :, h], images[:, shown], strict=True)
            decoded[w] = [decode(w, pixels, cache) for pixels in images]
    for j, name in enumerate(A.NAMES):
        recount(rows[name], {w: np.full_like(r, j) for w, r in key.items()}, decoded, truth)
    best = {w: np.full_like(r, np.argmax([rows[k]["pct"][w] for k in A.NAMES]))
            for w, r in key.items()}
    for name, choice in (("Auto", suffix), ("Informed", best), ("Key", key)):
        recount(rows[name], choice, decoded, truth)
    return dict(auto=rows["Key"]["pct"], choices=rows["Key"]["choice"],
                passed=A.joint_scores.passes(rows["Key"]), suffix=rows["Auto"]["pct"],
                suffix_choices=rows["Auto"]["choice"], informed=rows["Informed"]["pct"],
                forced=[rows[k]["pct"] for k in A.NAMES])


def summarize(rows, chosen):
    visits, writer = writer_stats(chosen)
    require(set(rows) == {str(t) for t in SAVES}, "Missing reading")
    passed = [t for t in SAVES if rows[str(t)]["passed"]]
    return dict(visits=visits, writer=writer, rows=rows,
                mean_joint=sum(rows[str(t)]["auto"]["joint"] for t in A.ENDS)/4,
                first_pass=passed[0] if passed else None, all_ends=all(t in passed for t in A.ENDS),
                sustained=all(t in passed for t in SAVES if t >= 24000))


def result(arms, different):
    spread, guard = arms["Spread"], arms["Guard"]
    gain = guard["mean_joint"] - spread["mean_joint"]
    before, after, end = (spread["rows"][str(t)]["forced"][0]["D"]
                          for t in (BEFORE, AFTER, 576000))
    saved = guard["rows"]["576000"]["forced"][0]["D"]
    destructive = (different == [BEFORE//500] and before >= 80 and before-after >= 30
                   and end < 80 and saved >= 80)
    return dict(arms=arms, different=different, gain=gain, destructive=destructive,
                advance=guard["all_ends"] and guard["sustained"] and gain >= 10)


def audit(out, vision, tape, discs, parent):
    require(ARMS == ("Spread", "Guard") and len(SAVES) == 43
            and SAVES == tuple(sorted(A.train.SAVES+(BEFORE, AFTER))), "Unexpected schedule")
    hashes, episodes = A.stream(tape, SAVES)
    keys, held, reference = inputs(parent, vision, tape)
    _, source = A.original(discs, 960000)
    codec, net = A.initial(vision, "cuda")
    logs, routes = {}, {}
    for arm in ARMS:
        folder = out/arm
        chosen, routes[arm] = selection(folder, keys, held, reference)
        logs[arm] = training(folder, hashes, chosen, source)
        A.states(folder, 3, discs, codec, net, episodes, logs[arm], SAVES, False)
        collision(folder, codec, net, episodes[BEFORE], logs[arm])
        print(arm, "all writer decisions, opening episodes and collision verified", flush=True)
    different = prefix(out, logs)
    arms, cache, truth = {}, {}, targets()
    for arm in ARMS:
        folder = out/arm
        rows = {}
        for i, t in enumerate(SAVES):
            key = {w: routes[arm][w][i] for w in S.WORLDS}
            path = folder/f"test_{t}.npz"
            data = json.loads(path.with_suffix(".json").read_text())
            rows[str(t)] = reading(path, data, key, cache, truth)
        arms[arm] = summarize(rows, logs[arm][0])
        print(arm, "all 43 readings recounted", arms[arm]["writer"], flush=True)
    final = result(arms, different)
    print({k: v for k, v in final.items() if k != "arms"}, flush=True)
    archive(out/"summary.json", final, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "tape", "discs", "parent"):
        p.add_argument("--"+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    audit(**vars(p.parse_args()))
