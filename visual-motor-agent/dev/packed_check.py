"""Task 00310. Independently audit shared weights, private state and a writer collision."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import mse_loss

import assignment_check as A
import folio_check as F
from folio_check import require
from folio_eval import archive
import rates_check as R
import vectors_check as V
import writer_check as W
from writer_train import ARMS, COLLISION, SAVES


BEFORE, AFTER = COLLISION
WORLDS = ("A", "D", "Discs")
REQUIRED = tuple(t for t in SAVES if t >= 24000)


def rate_choice(summary):
    """Reapply the acquisition decision before looking at the long runs."""
    result = R.decide(copy.deepcopy(summary["arms"]))
    name = result["preferred"]
    require(result["advance"] and summary["advance"] and name == summary["preferred"]
            and name in ("Triple", "Ten"), "No verified successful rate")
    require(summary["arms"][name]["lr"] == R.RATES[name], "Wrong selected rate")
    return name, R.RATES[name]


def training(folder, control, rate, hashes, chosen, source, lr):
    info = json.loads((folder/"info.json").read_text())
    ref = json.loads((control/"info.json").read_text())
    require(info == dict(ref, lr=lr, rate=rate.name, private=15808, shared=2683392)
            and ref["arm"] == folder.name and ref["saves"] == list(SAVES)
            and ref["source"] == source and ref["base_sha256"] == F.SHA256
            and ref["prior_updates"] == 900480 and ref["frames_sha256"] == W.S.TAPE,
            "Different training setup")
    with np.load(folder/"selection.npz") as x, np.load(control/"selection.npz") as y:
        for k in ("chosen", "counts", "sums", *(w+"_route" for w in WORLDS)):
            np.testing.assert_array_equal(x[k], y[k], strict=True)
    for arm in (folder, control):
        with np.load(arm/"training.npz") as f:
            np.testing.assert_array_equal(f["sha256"], hashes, strict=True)
            np.testing.assert_array_equal(f["chosen"], chosen, strict=True)
            if arm == folder:
                losses = f["losses"]
    require(losses.shape == (1632, 469, 2) and losses.dtype == np.float32
            and np.isfinite(losses).all() and (losses >= 0).all(), "Invalid update costs")
    require((chosen[:192] == 0).all(), "Initial D visit must use slot zero")
    with np.load(rate/"training.npz") as f:
        np.testing.assert_array_equal(losses[:192], f["losses"], strict=True)
        np.testing.assert_array_equal(hashes[:192], f["sha256"], strict=True)
    return chosen, None, losses


def snapshot(f, ids, clocks, previous):
    require(set(f) == {"indices", "values", "moments", "steps"}, "Unexpected packed layout")
    np.testing.assert_array_equal(f["indices"], ids, strict=True)
    v, m, steps = f["values"], f["moments"], f["steps"]
    np.testing.assert_array_equal(steps, clocks, strict=True)
    require(v.shape == (3, len(ids)) and m.shape == (3, 2, len(ids))
            and v.dtype == m.dtype == np.float32 and np.isfinite(v).all()
            and np.isfinite(m).all() and (m[:, 1] >= 0).all(), "Invalid private state")
    old_v, old_m, old_steps = previous
    idle = steps == old_steps
    np.testing.assert_array_equal(v[idle], old_v[idle], strict=True)
    np.testing.assert_array_equal(m[idle], old_m[idle], strict=True)
    return v, m, steps


def states(folder, control, rate, base, ids, chosen):
    prior = base["updates"]
    require(prior == 900480, "Wrong original optimizer clock")
    original = [np.repeat(base[k].numpy()[..., ids][None], 3, axis=0) for k in ("weights", "moments")]
    previous = (*original, np.full(3, prior, np.int64))
    result = {}
    for t in SAVES:
        clocks = prior + 469*np.bincount(chosen[:t//500], minlength=3)
        with np.load(control/f"{t}.npz") as f:
            np.testing.assert_array_equal(f["steps"], clocks, strict=True)
        with np.load(folder/f"{t}.npz") as f:
            previous = result[t] = snapshot(f, ids, clocks, previous)
        if t <= 96000:
            with np.load(rate/f"{t}.npz") as f:
                np.testing.assert_array_equal(f["indices"], ids, strict=True)
                for key, values in zip(("values", "moments", "step"), previous, strict=True):
                    np.testing.assert_array_equal(f[key], values[0], strict=True)
    return result


def replay(codec, net, base, ids, state, movie, lr, device="cuda"):
    """One AdamW per-parameter state. After each update restore every shared value."""
    values, moments, step = state
    net = copy.deepcopy(net).requires_grad_(True)
    fixed = base["weights"].to(device)
    edited = torch.from_numpy(ids).to(device)
    mask = torch.zeros_like(fixed, dtype=torch.bool)
    mask[edited] = True
    weights = fixed.index_copy(0, edited, torch.from_numpy(values).to(device))
    V.M.bind(weights, net.parameters())
    m = base["moments"].to(device).index_copy(1, edited, torch.from_numpy(moments).to(device))
    cuda = fixed.is_cuda
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0., fused=cuda, capturable=cuda)
    offset = 0
    for p in net.parameters():
        end = offset+p.numel()
        a, b = m[:, offset:end]
        opt.state[p] = dict(step=torch.tensor(float(step), device=device),
                            exp_avg=a.view_as(p).contiguous(), exp_avg_sq=b.view_as(p).contiguous())
        offset = end
    require(offset == fixed.numel(), "Wrong working predictor")
    frames = torch.from_numpy(movie[None]).to(device)
    losses = []
    for j in range(len(movie)-31):
        batch = frames[:, j:j+32]
        z, target = codec.codes(batch[:, :24]), batch[:, 24:]
        latent = z[:, -1:] + net.ahead_block(z)
        code = mse_loss(latent, codec.codes(target))
        pixel = mse_loss(codec.paint(latent), target.float()/255)
        losses.append(torch.stack([code, pixel]).detach())
        (code+pixel).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            weights = torch.where(mask, V.M.flat(net.parameters()), fixed)
            V.M.bind(weights, net.parameters())
    require(all(opt.state[p]["step"].item() == step+len(losses) for p in net.parameters()),
            "Wrong replay clock")
    private = [V.M.flat(opt.state[p][k] for p in net.parameters())[edited]
               for k in ("exp_avg", "exp_avg_sq")]
    return (weights[edited].cpu().numpy(), torch.stack(private).cpu().numpy(),
            torch.stack(losses).cpu().numpy())


def collision(codec, net, base, ids, states, episode, log, lr):
    i = BEFORE//500
    j = log[0][i]
    initial = tuple(v[j] for v in states[BEFORE])
    values, moments, losses = replay(codec, net, base, ids, initial, episode, lr)
    np.testing.assert_array_equal(losses, log[2][i], strict=True)
    np.testing.assert_array_equal(values, states[AFTER][0][j], strict=True)
    np.testing.assert_array_equal(moments, states[AFTER][1][j], strict=True)


def match_rate(path, rate, rows):
    # Trained, original, original. Slot numbering differs, so verify ties separately.
    expected = json.loads((rate/path.with_suffix(".json").name).read_text())
    with np.load(path) as f, np.load(rate/path.name) as ref:
        for w in WORLDS:
            for suffix in ("_loss", "_pixels", "_sample"):
                key = w+suffix
                np.testing.assert_array_equal(f[key], ref[key][[1, 0, 0]], strict=True)
    for arm, other in (("First", "Second"), ("Second", "First"), ("Third", "First")):
        for k in ("pct", "A", "D", "pairs", "Discs"):
            require(rows[arm][k] == expected[other][k], "Different initial view score")


def probe(path, model, inputs, base, ids, values, cache):
    """Reconstruct each view from the untouched parent and the verified vector mask."""
    tests = []
    for v in values:
        key = hashlib.sha256(v).digest()
        if key not in cache:
            w = base["weights"].index_copy(0, torch.from_numpy(ids), torch.from_numpy(v))
            cache[key] = V.predict_cpu(model, inputs, w)
        tests.append(cache[key])
    stacked = {w: (inputs[w][0], np.stack([a[w][1] for a in tests]), np.stack([a[w][2] for a in tests]))
               for w in WORLDS}
    with np.load(path) as f:
        return V.check_candidates(f, stacked, f"{path.parent.name}/{path.stem}")


def performance(rows):
    require(set(rows) == set(map(str, SAVES)), "Missing readings")
    ends = [rows[str(t)]["auto"]["joint"] for t in A.ENDS]
    failed = [t for t in REQUIRED if not rows[str(t)]["passed"]]
    worst = {}
    for k in ("joint", "D", "Discs", "A", "poison"):
        pct, t = min((rows[str(t)]["auto"][k], t) for t in REQUIRED)
        worst[k] = dict(pct=pct, tick=t)
    return dict(first_pass=next((t for t in SAVES if rows[str(t)]["passed"]), None),
                ends=ends, mean_joint=sum(ends)/4, worst=worst, failed=failed)


def summarize(rows, chosen, full):
    result = W.summarize(rows, chosen)
    for source in (result, full):
        check = W.summarize(source["rows"], chosen)
        require(all(source[k] == v for k, v in check.items()), "Different schedule or invalid summary")
    require(all(rows[t]["choices"] == full["rows"][t]["choices"] for t in rows),
            "Changed key selection counts")
    ours, reference = performance(rows), performance(full["rows"])
    result.update(**ours, full=reference, gain=ours["mean_joint"]-reference["mean_joint"])
    return result


def decision(arms, different, rate):
    require(different == [BEFORE//500], "Expected one disputed episode")
    spread, guard = arms["Spread"], arms["Guard"]
    changes = {}
    for name, arm in arms.items():
        scores = {t: arm["rows"][str(t)]["forced"][0]["D"] for t in SAVES if BEFORE <= t <= A.ENDS[2]}
        changes[name] = dict(before=scores[BEFORE], after=scores[AFTER], end=scores[A.ENDS[2]],
                             drop=scores[BEFORE]-scores[AFTER],
                             below=all(v < 80 for t, v in scores.items() if t >= AFTER))
    hit = changes["Spread"]
    return dict(arms=arms, different=different, rate=rate, collision=changes, gain=guard["gain"],
                destructive=hit["drop"] >= 30 and hit["below"],
                advance=guard["sustained"] and guard["all_ends"] and guard["gain"] >= -5)


def audit(out, vision, discs, tape, parent, full, rates):
    require(SAVES == W.SAVES and tuple(t for t in SAVES if t <= 96000) == R.SAVES, "Clock mismatch")
    name, lr = rate_choice(json.loads((rates/"summary.json").read_text()))
    rate = rates/name
    base, source = V.original(discs, 960000)
    info = json.loads((rate/"info.json").read_text())
    require(info["arm"] == name and info["source"] == source and info["lr"] == lr, "Wrong parent")
    hashes, episodes = A.stream(tape, SAVES)
    keys, held, reference = W.inputs(parent, vision, tape)
    codec, net = V.initial(vision, "cuda")
    ids = V.expected("Vectors", net)
    logs, routes, snapshots = {}, {}, {}
    for arm in ARMS:
        folder, control = out/arm, full/arm
        chosen, routes[arm] = W.selection(folder, keys, held, reference)
        logs[arm] = training(folder, control, rate, hashes, chosen, source, lr)
        snapshots[arm] = states(folder, control, rate, base, ids, chosen)
        collision(codec, net, base, ids, snapshots[arm], episodes[BEFORE], logs[arm], lr)
        print(arm, "matched routing, clocks, private states and all 469 disputed updates", flush=True)
    different = W.prefix(out, logs)
    recorded = json.loads((full/"summary.json").read_text())["arms"]
    model = F.initial(vision)
    probes, truth = V.probe_inputs(model), W.targets()
    arms, decoded, cpu = {}, {}, {}
    for arm in ARMS:
        rows = {}
        for i, t in enumerate(SAVES):
            path = out/arm/f"test_{t}.npz"
            data = json.loads(path.with_suffix(".json").read_text())
            if t <= 96000:
                match_rate(path, rate, data)
            if t in (*A.ENDS, BEFORE, AFTER):
                probe(path, model, probes, base, ids, snapshots[arm][t][0], cpu)
            key = {w: routes[arm][w][i] for w in WORLDS}
            rows[str(t)] = W.reading(path, data, key, decoded, truth)
        arms[arm] = summarize(rows, logs[arm][0], recorded[arm])
        print(arm, "all readings verified, mean joint", arms[arm]["mean_joint"], flush=True)
    result = decision(arms, different, name)
    print({k: v for k, v in result.items() if k != "arms"}, flush=True)
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "tape", "parent", "full", "rates"):
        p.add_argument("--"+k, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    audit(**vars(p.parse_args()))
