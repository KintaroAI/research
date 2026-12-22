"""Task 00382. Reconstruct writer trajectories and read all five predictors independently."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import assignment_check as A
import cross_discs
from folio_check import require
from folio_eval import archive
import writer_check as W

ARMS = ("Greedy", "Quarter")
NAMES = ("First", "Second", "Third", "Fourth", "Fifth")
N = len(NAMES)
VISITS = (("A", 2000, 48), ("D", 0, 48), ("Discs", 960, 48),
          ("A", 2048, 24), ("D", 48, 24))
PRIOR, WIDTH = 900480, 2699200
SIZES = dict(A=896, D=896, Discs=1024)


def schedule(visits):
    bounds, ticks, plan = [0], [0], []
    for world, first, count in visits:
        require(world in SIZES and first >= 0 and count > 0, "Invalid visit")
        plan.extend((world, i) for i in range(first, first+count))
        lengths = {500*count} | {t for t in (500, 3000, 6000, 12000, 24000) if t < 500*count}
        ticks.extend(bounds[-1]+k for k in sorted(lengths))
        bounds.append(500*len(plan))
    return tuple(bounds), tuple(ticks), tuple(plan)


def recording(tape, plan, ticks):
    """Rebuild all episodes, excluding pretraining and the open exam modulo both rule cycles."""
    frames = np.load(tape, mmap_mode="r")
    require(frames.dtype == np.uint8 and frames.shape == (720000, 64, 64)
            and hashlib.sha256(frames).hexdigest() == W.S.TAPE, "Wrong motion stream")
    seen = {A.C.identity(board) for board in A.C.C.grids()}
    seen.update(A.C.identity(A.grid("A", i)) for i in range(0, 1920, 2))
    require(len(seen) == 1088, "Repeated initial board")
    hashes, episodes, motion = [], {}, set()
    for idx, (world, i) in enumerate(plan):
        if world == "Discs":
            require(960 <= i < len(frames)//500 and i not in motion, "Repeated motion episode")
            motion.add(i)
            x = frames[500*i:500*(i+1)]
        else:
            board = A.grid(world, i)
            key = A.C.identity(board)
            require(key not in seen, "Overlapping board orbits")
            seen.add(key)
            x = A.C.C.pixels(A.C.pages(world, board))[(np.arange(500)//7) % 16]
        hashes.append(np.frombuffer(hashlib.sha256(x).digest(), np.uint8))
        if 500*idx in ticks:
            episodes[500*idx] = x.copy()
    return np.stack(hashes), episodes


def decisions(arm, costs):
    """Compare in float64 after summing each pair of observed float32 errors."""
    require(arm in ARMS and costs.dtype == np.float32 and costs.ndim == 3 and costs.shape[1:] == (N, 2)
            and (costs >= 0).all(), "Bad prediction errors")
    errors = (costs[:, :, 0]+costs[:, :, 1]).astype(np.float64)
    require(np.isfinite(errors).all(), "Nonfinite combined cost")
    winner = errors.argmin(1).astype(np.uint8)
    if arm == "Quarter":
        for i in range(1, len(errors)):
            if 4*errors[i, winner[i]] >= 3*errors[i, winner[i-1]]:
                winner[i] = winner[i-1]
    return winner


def check_idle(history, writers):
    """A writer changes its parameters and moments. Every other row is byte stable."""
    require(history.dtype == np.uint8 and history.shape == (len(writers)+1, N, 32),
            "Invalid row digests")
    changed = (history[1:] != history[:-1]).any(axis=2)
    np.testing.assert_array_equal(changed, writers[:, None] == np.arange(N), strict=True)


def digest(weights, moments):
    h = hashlib.sha256(weights)
    h.update(moments)
    return np.frombuffer(h.digest(), np.uint8)


def content(folder, token, shape):
    require(isinstance(token, str) and len(token) == 64 and all(c in "0123456789abcdef" for c in token),
            "Bad checkpoint identifier")
    a = np.load(folder/f"{token}.npy")
    require(a.shape == shape and a.dtype == np.float32 and np.isfinite(a).all()
            and hashlib.sha256(a).hexdigest() == token, "Invalid checkpoint contents")
    return a


def checkpoint(folder, t, full, writers, history):
    record = json.loads((folder/f"state_{t}.json").read_text())
    w, m, steps = (record[k] for k in ("weights", "moments", "steps"))
    require(len(w) == N and ((full and len(m) == N) or (not full and m is None)), "Bad checkpoint")
    clocks = PRIOR + 469*np.bincount(writers[:t//500], minlength=N)
    np.testing.assert_array_equal(np.array(steps), clocks, strict=True)
    weights = np.stack([content(folder/"weights", token, (WIDTH,)) for token in w])
    moments = None
    if full:
        moments = np.stack([content(folder/"moments", token, (2, WIDTH)) for token in m])
        require((moments[:, 1] >= 0).all(), "Negative second moment")
        hashes = np.stack([digest(a, b) for a, b in zip(weights, moments, strict=True)])
        np.testing.assert_array_equal(hashes, history[t//500], strict=True)
    return weights, moments, clocks, w


@torch.inference_mode()
def cases(codec):
    """Use the independent renderer. The observed suffix cannot affect the four prefix codes."""
    output = {}
    for world, size in SIZES.items():
        x = cross_discs.cases()[0] if world == "Discs" else W.S.visible(world)
        require(x.shape == (size, 24, 64, 64) and x.dtype == np.uint8, "Invalid open set")
        output[world] = []
        for frames in torch.from_numpy(x).split(64):
            full = frames.cuda()
            masked = full.clone()
            masked[:, 16:] = 0
            z = codec.codes(full)
            require(torch.equal(codec.codes(masked)[:, :4], z[:, :4]), "Prefix sees suffix")
            output[world].append((z, full[:, 16:]))
    return output


@torch.inference_mode()
def predict(codec, net, weights, histories):
    """Predict and score every observed suffix, then independently predict the future."""
    net.requires_grad_(False)
    A.M.bind(torch.from_numpy(weights).cuda(), net.parameters())
    arrays = {}
    for world, batches in histories.items():
        losses, pictures = [], []
        for z, observed in batches:
            prefix = z[:, :4].contiguous()
            # The decoder flattens clips using view, so add the residual
            # to the last contiguous clip, preserving its memory layout.
            y = prefix[:, 3:] + net.ahead_block(prefix)
            latent = (y - z[:, 4:]).square().mean((1, 2, 3, 4))
            visual = (codec.paint(y) - observed.float()/255).square().mean((1, 2, 3))
            losses.append(torch.stack((latent, visual), 1))
            pictures.append(codec.paint(z[:, 5:] + net.ahead_block(z)))
        raw = torch.cat(pictures)
        require(torch.isfinite(raw).all().item(), "Invalid decoded images")
        pixels = (raw*255).round().clamp(0, 255).byte()
        rows, horizon = ([0], 7) if world == "Discs" else ([0, 384], 6)
        arrays[world+"_pixels"] = pixels[:, horizon].contiguous().cpu().numpy()
        arrays[world+"_sample"] = pixels[rows].cpu().numpy()
        arrays[world+"_loss"] = torch.cat(losses).cpu().numpy()
    return arrays


def read_forecast(path, expected):
    with np.load(path) as data:
        require(set(data) == set(expected), "Invalid forecast inventory")
        for key, value in expected.items():
            np.testing.assert_array_equal(data[key], value, strict=True, err_msg=f"{path} {key}")
    costs = {w:expected[w+"_loss"] for w in SIZES}
    require(all(np.isfinite(c).all() and (c >= 0).all() for c in costs.values()), "Bad open losses")
    return costs, {w:W.decode(w, expected[w+"_pixels"], {}) for w in SIZES}


def trace(folder, hashes, choose=decisions):
    with np.load(folder/"training.npz") as data:
        np.testing.assert_array_equal(data["sha256"], hashes, strict=True)
        costs, losses = data["scores"], data["losses"]
        require(len(costs) == len(hashes) and losses.shape == (len(hashes), 469, 2)
                and losses.dtype == np.float32 and np.isfinite(losses).all() and (losses >= 0).all(),
                "Invalid training evidence")
        writers = choose(folder.name, costs)
        np.testing.assert_array_equal(writers, data["chosen"], strict=True)
        history = data["row_sha256"]
        check_idle(history, writers)
    return writers, costs, losses, history


def shared_prefix(logs):
    """The first different decision still uses exactly the same evidence."""
    a, b = logs
    differences = np.flatnonzero(a[0] != b[0])
    stop = int(differences[0]) if len(differences) else len(a[0])
    np.testing.assert_array_equal(a[1][:stop+1], b[1][:stop+1], strict=True)
    np.testing.assert_array_equal(a[2][:stop], b[2][:stop], strict=True)
    np.testing.assert_array_equal(a[3][:stop+1], b[3][:stop+1], strict=True)
    return stop


def states(folder, log, ticks, bounds, episodes, codec, net, base, replay):
    writers, costs, losses, history = log
    previous, expected = None, None
    tokens, count = {}, 0
    for t in ticks:
        weights, moments, clocks, names = checkpoint(folder, t, t in bounds, writers, history)
        tokens[t] = names
        if t == 0:
            for j in range(N):
                np.testing.assert_array_equal(weights[j], base["weights"].numpy(), strict=True)
                np.testing.assert_array_equal(moments[j], base["moments"].numpy(), strict=True)
        else:
            idle = previous[0] == clocks
            np.testing.assert_array_equal(previous[1][idle], weights[idle], strict=True)
        previous = clocks, weights
        if expected is not None:
            np.testing.assert_array_equal(weights, expected, strict=True)
            expected = None
        if t in episodes:
            i = t//500
            x = episodes[t]
            np.testing.assert_array_equal(A.evidence(codec, net, weights, x), costs[i], strict=True)
            if replay and t in bounds:
                # A separate per-parameter AdamW reconstructs every loss and the
                # first saved weights of each visit, without changing the bank.
                j = writers[i]
                require(t+500 in ticks, "Missing replay checkpoint")
                expected = weights.copy()
                expected[j] = A.replay(codec, net, x, weights[j], moments[j], clocks[j], losses[i])
                count += 469
    require(expected is None, "Unverified replayed state")
    require(set(p.stem for p in (folder/"weights").glob("*.npy"))
            == {k for keys in tokens.values() for k in keys}, "Unexpected predictor file")
    return tokens, count


def verify_candidates(folder, tokens, codec, net, inputs, workers):
    """Regenerate every distinct model output using CUDA, decode on CPU."""
    keys = dict.fromkeys(k for row in tokens.values() for k in row)
    directory = folder/"forecasts"
    require(set(f.stem for f in directory.glob("*.npz")) == set(keys), "Incorrect forecast set")
    queue = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for token in keys:
            vector = content(folder/"weights", token, (WIDTH,))
            result = predict(codec, net, vector, inputs)
            queue[token] = pool.submit(read_forecast, directory/f"{token}.npz", result)
    return {k:f.result() for k, f in queue.items()}


def recount(row, indices, decoded, targets):
    """Read the selected cells and motion detections and verify all integer counts."""
    truth, hits = {}, {}
    for w in SIZES:
        ids = indices[w]
        require(row["choice"][w] == np.bincount(ids, minlength=N).tolist(), "Wrong route totals")
        if w == "Discs":
            W.motion(decoded[w], ids, row[w])
            continue
        guess, clear = (np.stack(field)[ids, np.arange(SIZES[w])].reshape(7, 128, 16)
                        for field in zip(*decoded[w], strict=True))
        truth[w], last, other = targets[w]
        require(row[w] == W.C.counts(truth[w], guess, clear, last, other), "Incorrect letter counts")
        correct = guess == truth[w]
        hits[w] = [(correct, correct & clear)]
    pairs = W.cross.paired(hits, truth, 0)
    require(pairs == row["pairs"] and pairs["disagree"]["total"] == 13349, "Wrong pair score")
    percents = dict(A=100*row["A"]["correct"]/14336, D=100*row["D"]["correct"]/14336,
                    joint=100*pairs["disagree"]["both"]/13349,
                    Discs=100*row["Discs"]["food"]["hits"]/2048,
                    poison=100*row["Discs"]["poison"]["hits"]/2048)
    require(row["pct"] == percents, "Incorrect accuracy")


def distinct(decoded, truth, rows):
    """Which fixed sets of different predictors could meet the absolute thresholds?

    Diagnostic only. Use no true answers for the deployed decision.
    """
    disputed = (truth["A"][0] != truth["D"][0]).reshape(896, 16)
    hits = {w:[ans[0] == truth[w][0].reshape(896, 16) for ans in decoded[w]] for w in ("A", "D")}
    food = [i for i, k in enumerate(NAMES) if rows[k]["pct"]["Discs"] >= 45]
    pairs = []
    for i, a in enumerate(hits["A"]):
        for j, d in enumerate(hits["D"]):
            if (i != j and rows[NAMES[i]]["pct"]["A"] >= 80 and rows[NAMES[j]]["pct"]["D"] >= 80
                    and 100*int((a & d & disputed).sum()) >= 60*int(disputed.sum())):
                pairs.append([i, j])
    return dict(pairs=pairs, food=food, all_three=any(k not in pair for pair in pairs for k in food))


def reading(path, keys, cache, truth):
    rows = json.loads(path.read_text())
    require(set(rows) == {"Auto", "Informed", *NAMES}, "Missing evaluation methods")
    decoded = {w:[cache[key][1][w] for key in keys] for w in SIZES}
    # Auto chooses only by the suffix the model has already observed.
    auto = {}
    for w in SIZES:
        costs = np.stack([cache[key][0][w] for key in keys])
        auto[w] = (costs[:, :, 0]+costs[:, :, 1]).argmin(0)
    recount(rows["Auto"], auto, decoded, truth)
    for j, name in enumerate(NAMES):
        recount(rows[name], {w:np.full(n, j) for w, n in SIZES.items()}, decoded, truth)
    best = {w:np.full(n, np.argmax([rows[k]["pct"][w] for k in NAMES])) for w, n in SIZES.items()}
    recount(rows["Informed"], best, decoded, truth)
    return rows, distinct(decoded, truth, rows)


def report(rows, fixed, writers, visits, bounds, ticks, late):
    per_visit = []
    for (w, _, _), a, b in zip(visits, bounds[:-1], bounds[1:], strict=True):
        ids = writers[a//500:b//500]
        per_visit.append(dict(world=w, start=a, end=b, episodes=np.bincount(ids, minlength=N).tolist(),
                              switches=int((ids[1:] != ids[:-1]).sum())))
    scores = {t:rows[str(t)]["Auto"]["pct"] for t in ticks}
    old = [t for t, p in scores.items() if p["A"] < 80 or p["Discs"] < 45]
    good = [t for t, p in scores.items() if t not in old and p["joint"] >= 60 and p["D"] >= 80]
    failed = [t for t in ticks if t >= late and t not in good]
    return dict(rows=rows, distinct=fixed, visits=per_visit, first_pass=next(iter(good), None),
                old_failures=old, late_failures=failed, switches=int((writers[1:] != writers[:-1]).sum()),
                all_three=all(fixed[str(t)]["all_three"] for t in ticks if t >= late))


def audit(out, vision, discs, tape, workers, replay, *, visits=VISITS, arms=ARMS, choose=decisions,
          margins=None, late=None, ticks=None, metadata=None):
    """Check a planned sequence and writer policies. Supply the independent decision rule."""
    require(workers > 0 and len(set(arms)) == len(arms) > 0, "Invalid workers or policies")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    bounds, required, plan = schedule(visits)
    ticks = required if ticks is None else tuple(ticks)
    require(set(required) <= set(ticks) and ticks == tuple(sorted(set(ticks))) and
            ticks[0] == 0 and ticks[-1] == bounds[-1] and all(t % 500 == 0 for t in ticks),
            "Unexpected readings")
    if late is None:
        late = next(bounds[i+1] for i, (w, _, _) in enumerate(visits) if w == "D")
    require(late in ticks, "Missing late boundary")
    if margins is None:
        margins = {"Greedy":0., "Quarter":.25}
    hashes, episodes = recording(tape, plan, ticks)
    base, source = A.original(discs, 960000)
    require(base["updates"] == PRIOR, "Wrong pretraining clock")
    codec, net = A.initial(vision, "cuda")
    reader = copy.deepcopy(net)
    logs = [trace(out/arm, hashes, choose) for arm in arms]
    prefix = min((shared_prefix((logs[0], log)) for log in logs[1:]), default=len(plan))
    truth = W.targets()
    inputs = cases(codec)
    reports, devices = {}, {}
    for arm, log in zip(arms, logs, strict=True):
        folder = out/arm
        info = json.loads((folder/"info.json").read_text())
        expected = dict(arm=arm, seed=1, source=source, visits=[list(v) for v in visits],
                        saves=list(ticks), n=N, margin=margins[arm],
                        lr=3e-5, prior_updates=PRIOR, frames_sha256=W.S.TAPE,
                        base_sha256=W.F.SHA256, model=codec.cfg)
        if metadata is not None:
            expected.update(metadata[arm])
        require(all(info[k] == v for k, v in expected.items()), "Incorrect metadata")
        devices[arm] = info["device"]
        tokens, count = states(folder, log, ticks, bounds, episodes, codec, net, base, replay)
        print(arm, "checked", len(ticks), "states,", len(episodes),
              "suffix decisions from pixels and", count, "optimizer updates", flush=True)
        cache = verify_candidates(folder, tokens, codec, reader, inputs, workers)
        rows, fixed = {}, {}
        for t in ticks:
            rows[str(t)], fixed[str(t)] = reading(folder/f"test_{t}.json", tokens[t], cache, truth)
        result = report(rows, fixed, log[0], visits, bounds, ticks, late)
        result.update(forecasts=len(cache), replay_updates=count, states=len(ticks),
                      evidence_checks=len(episodes))
        reports[arm] = result
        print(arm, len(cache), "unique forecasts, first pass", result["first_pass"],
              "old failures", result["old_failures"], "late failures", result["late_failures"], flush=True)
    require(len(set(devices.values())) == 1, "Unmatched hardware")
    result = dict(arms=reports, devices=devices, common_episodes=prefix,
                  end=ticks[-1], saves=list(ticks))
    archive(out/"summary.json", result, False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("out", "vision", "discs", "tape"):
        parser.add_argument("--"+item, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    audit(**vars(parser.parse_args()))
