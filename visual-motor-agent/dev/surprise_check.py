"""Task 00308. Rebuild input frames and verify each writer from its causal history."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import assignment_check as A
import cross_check as cross
import folio_check as F
from folio_check import require
from folio_eval import archive
import shift_check as C
import spread_check as S
import writer_check as W


ARMS = ("Near", "Surprise")
VISITS = (("A", 5000, 480), ("D", 8000, 192), ("Discs", 120, 480),
          ("A", 5480, 240), ("D", 8192, 240))
ENDS = (240000, 336000, 576000, 696000, 816000)
STARTS = (0, *ENDS[:-1])
GRID = (500, 3000, 6000, 12000, 24000, 48000, 96000, 120000, 192000, 216000, 240000)
SAVES = (0, *(start+d for start, end in zip(STARTS, ENDS) for d in GRID if start+d <= end))
TAPE = "368ff38caff451b8485c55012a23bc43574baa9965f5e572b3914d06924d10d3"


def prior():
    # Exclude the entire lower index ranges, including the original training grids.
    seen = {cross.identity(b) for b in C.grids()}
    for w, n in (("A", 5000), ("D", 8000)):
        seen.update(cross.identity(S.grid(w, i)) for i in range(n))
    rng = np.random.default_rng(304)
    seen.update(cross.identity(rng.permutation(16).astype(np.uint8)) for _ in range(224))
    return seen


def stream(tape):
    frames = np.load(tape, mmap_mode="r", allow_pickle=False)
    require(frames.shape == (300000, 64, 64) and frames.dtype == np.uint8
            and hashlib.sha256(frames).hexdigest() == TAPE, "Wrong seed 2 tape")
    seen, episodes = prior(), {}
    histories = np.empty((1632, 24, 64, 64), np.uint8)
    hashes = np.empty((1632, 32), np.uint8)
    i = 0
    for (w, first, n), end in zip(VISITS, ENDS, strict=True):
        for j in range(first, first+n):
            if w == "Discs":
                x = frames[500*j:500*(j+1)]
            else:
                board = S.grid(w, j)
                orbit = cross.identity(board)
                require(orbit not in seen, "Repeated board orbit")
                seen.add(orbit)
                x = C.pixels(cross.pages(w, board))[(np.arange(500)//7) % 16]
            hashes[i] = np.frombuffer(hashlib.sha256(x).digest(), np.uint8)
            histories[i] = x[:24]
            if 500*i in SAVES:
                episodes[500*i] = x.copy()
            i += 1
        require(500*i == end, "Wrong visit boundary")
    return hashes, histories, episodes


@torch.inference_mode()
def inputs(out, vision, histories):
    model = F.initial(vision)
    with np.load(out/"features.npz") as f:
        keys = f["features"]
        held = {w: f[w] for w in S.WORLDS}
    S.verify_keys(model, histories, keys)
    for w in S.WORLDS:
        S.verify_keys(model, S.visible(w), held[w])
    return keys, held


def near(x, total, counts, previous):
    j = S.choose(x, total, counts, "Half")
    if counts[j] and previous is not None and previous != j:
        def similarity(i):
            return np.dot(total[i], x)/np.linalg.norm(total[i])
        if similarity(j)-similarity(previous) <= .05:
            return previous
    return j


def respond(j, costs, means, counts):
    """A single check against the old means. Prefer eligible occupied copies."""
    if counts[j] < 32 or costs[j] <= 3*means[j]:
        return j, False
    eligible = [i for i in range(3) if counts[i] >= 32 and costs[i] < costs[j]
                and costs[i] <= 3*means[i]]
    if eligible:
        return min(eligible, key=lambda i: costs[i]), True
    return next((i for i in range(3) if not counts[i]), j), True


def replay(keys, scores, arm, saves=SAVES):
    require(arm in ARMS and scores.shape == (len(keys), 3, 2) and scores.dtype == np.float32
            and np.isfinite(scores).all() and (scores >= 0).all(), "Invalid suffix evidence")
    errors = (scores[:, :, 0]+scores[:, :, 1]).astype(float)
    require(np.isfinite(errors).all(), "Nonfinite total loss")
    total = np.zeros((3, keys.shape[1]), float)
    counts, means = np.zeros(3, np.int64), np.zeros(3, float)
    chosen = np.empty(len(keys), np.uint8)
    initial = np.empty_like(chosen)
    alarms = np.zeros(len(keys), bool)
    events, snapshots = [], []
    for i, (x, error) in enumerate(zip(keys, errors, strict=True)):
        if 500*i in saves:
            snapshots.append((total.copy(), counts.copy(), means.copy()))
        j = near(x, total, counts, int(chosen[i-1]) if i else None)
        initial[i] = j
        if arm == "Surprise":
            j, alarms[i] = respond(j, error, means, counts)
        if alarms[i]:
            events.append(dict(episode=i, tick=500*i, near=int(initial[i]), chosen=j,
                               costs=error.tolist(), means=means.tolist(), counts=counts.tolist()))
        chosen[i] = j
        counts[j] += 1
        means[j] += (error[j]-means[j])/min(32, counts[j])
        total[j] += x
    snapshots.append((total, counts, means))
    sums, sizes, refs = (np.stack(x) for x in zip(*snapshots, strict=True))
    return dict(chosen=chosen, near=initial, alarm=alarms, sums=sums, counts=sizes, means=refs), events


def routes(state, held):
    """No writer preference, predictor or mutation for the visual-only open readout."""
    return {w: np.array([[S.choose(x, total, counts, "Half") for x in keys]
                         for total, counts in zip(state["sums"], state["counts"], strict=True)], np.uint8)
            for w, keys in held.items()}


def trace(folder, hashes, keys, held, source):
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm=folder.name, seed=1, motion_seed=2, source=source, visits=list(map(list, VISITS)), saves=list(SAVES),
                    lr=3.e-5, base_sha256=F.SHA256, frames_sha256=TAPE, prior_updates=900480)
    require(all(info[k] == v for k, v in expected.items()), "Wrong metadata")
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(f["sha256"], hashes, strict=True)
        chosen, scores, losses = f["chosen"], f["scores"], f["losses"]
    require(losses.shape == (1632, 469, 2) and losses.dtype == np.float32
            and np.isfinite(losses).all() and (losses >= 0).all(), "Invalid update losses")
    state, events = replay(keys, scores, folder.name)
    np.testing.assert_array_equal(chosen, state["chosen"], strict=True)
    open_ids = routes(state, held)
    with np.load(folder/"selection.npz") as f:
        for k in ("near", "alarm", "sums", "counts"):
            np.testing.assert_array_equal(f[k], state[k], strict=True)
        np.testing.assert_allclose(f["means"], state["means"], atol=1.e-13, rtol=1.e-13, strict=True)
        for w in S.WORLDS:
            np.testing.assert_array_equal(f[w+"_route"], open_ids[w], strict=True)
    return dict(**state, scores=scores, losses=losses, events=events, routes=open_ids)


def states(folder, codec, net, original, episodes, log):
    """Recompute prefix losses at every checkpoint and all 469 steps at each opening."""
    prior, last, full, expected = original["updates"], None, None, None
    require(prior == 900480, "Wrong parent clock")
    for t in SAVES:
        i = t//500
        with np.load(folder/f"{t}.npz") as f:
            w, steps = f["weights"], f["steps"]
            require(w.shape == (3, 2699200) and w.dtype == np.float32 and np.isfinite(w).all(),
                    "Bad weights")
            clocks = prior + 469*np.bincount(log["chosen"][:i], minlength=3)
            np.testing.assert_array_equal(steps, clocks, strict=True)
            if last is not None:
                idle = steps == last[0]
                np.testing.assert_array_equal(w[idle], last[1][idle], strict=True)
            last = steps, w
            if expected is not None:
                np.testing.assert_array_equal(w, expected, strict=True)
                expected = None
            if t == 0 or t in ENDS:
                m = f["moments"]
                require(m.shape == (3, 2, w.shape[1]) and m.dtype == np.float32
                        and np.isfinite(m).all() and (m[:, 1] >= 0).all(), "Bad moments")
                if full is None:
                    for j in range(3):
                        np.testing.assert_array_equal(w[j], original["weights"].numpy(), strict=True)
                        np.testing.assert_array_equal(m[j], original["moments"].numpy(), strict=True)
                else:
                    idle = steps == full[0]
                    np.testing.assert_array_equal(m[idle], full[1][idle], strict=True)
                full = steps, m
        if t < ENDS[-1]:
            x = episodes[t]
            costs = A.evidence(codec, net, w, x)
            np.testing.assert_array_equal(costs, log["scores"][i], strict=True)
            if t in STARTS:
                j = log["chosen"][i]
                expected = w.copy()
                expected[j] = A.replay(codec, net, x, w[j], m[j], steps[j], log["losses"][i])


def prefix(out, logs, saves=SAVES):
    a, b = (logs[k] for k in ARMS)
    different = np.flatnonzero(a["chosen"] != b["chosen"]).tolist()
    stop = different[0] if different else len(a["chosen"])
    # The observation that produces the split must itself be identical.
    for k in ("scores", "near"):
        np.testing.assert_array_equal(a[k][:stop+1], b[k][:stop+1], strict=True)
    np.testing.assert_array_equal(a["losses"][:stop], b["losses"][:stop], strict=True)
    for i, t in enumerate(saves):
        if t > 500*stop:
            break
        for k in ("sums", "counts", "means"):
            np.testing.assert_array_equal(a[k][i], b[k][i], strict=True)
        for w in S.WORLDS:
            np.testing.assert_array_equal(a["routes"][w][i], b["routes"][w][i], strict=True)
        for name in (f"{t}.npz", f"test_{t}.npz"):
            with np.load(out/"Near"/name) as x, np.load(out/"Surprise"/name) as y:
                require(set(x.files) == set(y.files), "Different prefix archives")
                for k in x.files:
                    np.testing.assert_array_equal(x[k], y[k], strict=True)
    return stop, different


def readings(folder, routes, cache, truth):
    results = {}
    for i, t in enumerate(SAVES):
        path = folder/f"test_{t}.npz"
        rows = json.loads(path.with_suffix(".json").read_text())
        key = {w: routes[w][i] for w in S.WORLDS}
        # The older audit uses the key as its primary readout. Here suffix is primary.
        r = W.reading(path, rows, key, cache, truth)
        results[str(t)] = dict(auto=r["suffix"], choices=r["suffix_choices"],
                               key=r["auto"], key_choices=r["choices"], key_passed=r["passed"],
                               passed=A.joint_scores.passes(rows["Auto"]),
                               forced=r["forced"], informed=r["informed"])
    return results


def summarize(log, rows):
    require(set(rows) == set(map(str, SAVES)), "Missing open reading")
    chosen, alarms = log["chosen"], log["alarm"]
    changed = chosen != log["near"]
    visits = []
    for (w, _, _), start, end in zip(VISITS, STARTS, ENDS, strict=True):
        block = slice(start//500, end//500)
        ids = chosen[block]
        visits.append(dict(world=w, start=start, end=end, episodes=np.bincount(ids, minlength=3).tolist(),
                           switches=int((ids[1:] != ids[:-1]).sum()), alarms=int(alarms[block].sum()),
                           changes=int(changed[block].sum())))
    intro = ENDS[0]//500
    after = [t for t in SAVES if t > ENDS[0]]
    required = [t for t in after if t >= ENDS[0]+24000]

    def worst(times, mode):
        low = {}
        for k in ("A", "D", "joint", "Discs", "poison"):
            pct, tick = min((rows[str(t)][mode][k], t) for t in times)
            low[k] = dict(pct=pct, tick=tick)
        return low

    passed = [t for t in SAVES if rows[str(t)]["passed"]]
    failures = [t for t in required if t not in passed]
    return dict(rows=rows, visits=visits, events=log["events"], alarms=int(alarms.sum()),
                reassignments=int(changed.sum()), changed=np.flatnonzero(changed).tolist(),
                distinct=bool(chosen[intro] not in chosen[:intro]), first_D=int(chosen[intro]),
                worst=worst(after, "auto"), worst_required=worst(required, "auto"),
                worst_key=worst(after, "key"), first_pass=passed[0] if passed else None,
                all_ends=all(t in passed for t in ENDS[1:]), sustained=not failures, failed=failures,
                mean_joint=sum(rows[str(t)]["auto"]["joint"] for t in ENDS[1:])/4,
                key_mean_joint=sum(rows[str(t)]["key"]["joint"] for t in ENDS[1:])/4)


def result(arms, common, different):
    row = arms["Surprise"]
    gain = row["mean_joint"] - arms["Near"]["mean_joint"]
    return dict(arms=arms, common_episodes=common, different=different, gain=gain,
                advance=row["distinct"] and row["sustained"] and gain >= 10)


def audit(out, tape, vision, discs):
    hashes, histories, episodes = stream(tape)
    keys, held = inputs(out, vision, histories)
    print("Reconstructed all training and open keys", flush=True)
    original, source = A.original(discs, 960000)
    codec, net = A.initial(vision, "cuda")
    logs = {}
    for arm in ARMS:
        folder = out/arm
        logs[arm] = trace(folder, hashes, keys, held, source)
        states(folder, codec, net, original, episodes, logs[arm])
        print(arm, "all routes, clocks, observed costs at every saved start and five openings", flush=True)
    common, different = prefix(out, logs)
    arms, cache, truth = {}, {}, W.targets()
    for arm in ARMS:
        rows = readings(out/arm, logs[arm]["routes"], cache, truth)
        stats = arms[arm] = summarize(logs[arm], rows)
        print(arm, "all readings checked, alarms, changed and mean joint",
              stats["alarms"], stats["reassignments"], stats["mean_joint"], flush=True)
    summary = result(arms, common, different)
    print("common episodes, gain and advance", common, summary["gain"], summary["advance"])
    archive(out/"summary.json", summary, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "tape", "discs"):
        p.add_argument("--"+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    audit(**vars(p.parse_args()))
