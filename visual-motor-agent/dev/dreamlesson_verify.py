"""Task 486. Independent CPU replay of real histories, frozen dreams and lamp targets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cursor_check import array, require
import eight_verify as check
import livemaze_verify as live
import longmentor_verify as prior
import mazecursor_verify as maze
import mazementor_verify as mentor
import paired_verify as probes
from pairedbase import initial
from randommoves_verify import REFERENCE, periods
from ratecontrol_check import exact, manifest, verified


START, STOP = 12000, 24000
AUDIT = (12001, 12002, 12006, 12500, 23500, 24000)


def branch_plan(data):
    """Pre-draw by absolute decision. Skipped ticks must not shift later suffixes."""
    step = data["step"]
    cursor, goal = data["before"][:, :2].T
    i = np.flatnonzero((np.arange(len(step)) >= START) & (step > 0) & (step <= 28) & (cursor != goal))
    suffix = np.random.default_rng(48601).integers(4, size=(STOP, 4, 3), dtype=np.int8)
    commands = np.empty((len(i), 4, 4), np.int8)
    commands[:, :, 0] = np.arange(4)
    commands[:, :, 1:] = suffix[i]
    return i, commands


def choose(starts, decoded):
    """Read only imagined tiles. Rank first by time, then by opening direction."""
    n = len(starts)
    chosen = np.full(n, -1, np.int8)
    arrival = np.zeros(n, np.int8)
    valid = (decoded[..., :2] >= 0).all((2, 3))
    prior_cells = [starts[:, :1]]
    for t in range(4):
        now = decoded[:, :, t]
        valid &= (now[..., 1:] == starts[:, None, 1:]).all(-1)
        for earlier in prior_cells:
            valid &= earlier != now[..., 0]
        prior_cells.append(now[..., 0])
        for a in range(4):
            winner = (chosen < 0) & valid[:, a] & (now[:, a, 0] == starts[:, 1])
            chosen[winner] = a
            arrival[winner] = t+1
    return chosen, arrival


def digest_inputs(film, index, lamp, commands, pixels, chunk=24):
    """Rebuild raw issued histories in tick, step, branch order without simulator frames."""
    samples = []
    digest = hashlib.sha256()
    roots = np.unique(np.linspace(0, len(index)-1, 5, dtype=int))
    for j in range(0, len(index), chunk):
        ids = np.arange(j, min(j+chunk, len(index)))
        k = len(ids)
        movie = np.empty((k, 4, 32, 64, 64), np.uint8)
        movie[:, :, :24] = film[2*index[ids, None]+np.arange(24)][:, None]
        for t in range(4):
            p = 24+2*t
            movie[:, :, p, 16:] = movie[:, :, p-1, 16:]
            movie[:, :, p+1, 16:] = pixels[ids, :, t, 16:]
            strip = movie[:, :, p:p+2, :16]
            strip[:] = 22
            for a in range(5):
                x = 8+10*a
                strip[..., 4:12, x:x+8] = 48
                row, col = np.where(commands[ids, :, t] == a)
                strip[row, col, :, 4:12, x:x+8] = lamp[ids[row], None]
        windows = np.stack([movie[:, :, 2*t+1:2*t+25] for t in range(4)], axis=1)
        digest.update(np.ascontiguousarray(windows))
        for r in np.intersect1d(roots, ids):
            x = windows[r-j].reshape(16, 24, 64, 64).copy()
            y = pixels[r].swapaxes(0, 1).reshape(16, 64, 64)
            samples.append((x, y))
    return digest.hexdigest(), samples


def lamp_losses(forecasts, chosen, lamps, loss):
    """Check unrounded training loss using the tight interval allowed by each saved pixel."""
    n = len(chosen)
    array(loss, (n,), np.float32, "lesson loss")
    target = np.full((n, 5, 8, 8), 48., np.float64)
    target[np.arange(n), chosen] = lamps
    x = np.stack([forecasts[:, 4:12, i:i+8] for i in range(8, 49, 10)], axis=1).astype(np.float64)
    bottom = np.maximum(0, x-.5)
    top = np.minimum(255, x+.5)
    nearest = np.maximum(0, np.maximum(bottom-target, target-top))
    farthest = np.maximum(target-bottom, top-target)
    lo, hi = [np.sum(v*v, axis=(1, 2, 3))/(255**2*4096) for v in (nearest, farthest)]
    require(((loss >= lo-1e-8) & (loss <= hi+1e-8)).all(), "Invalid lamp supervision")


def dream_check(out, data, plan, film, frozen, codec, net):
    saved = check.load(out/"dreams.npz")
    idx, moves = branch_plan(data)
    exact(saved["ticks"], idx+1, "eligible mid-game decisions")
    exact(saved["actions"], moves, "fixed scripts")
    pixels = array(saved["results"], (*moves.shape, 64, 64), np.uint8, "imagined boards")
    lamp = plan["lights"][data["game"][idx], data["step"][idx]]
    digest, samples = digest_inputs(film, idx, lamp, moves, pixels)
    require(saved["history_sha256"].item() == digest, "Wrong teacher histories")
    maximum = 0
    for x, y in samples:
        z, _ = check.predict(codec, net, frozen, x)
        maximum = max(maximum, check.close_pixels(z[:, 0], y, "12k teacher"))
    print("Verified", len(idx), "histories and", len(samples)*16, "CPU dreams, max difference", maximum, flush=True)
    decoded = np.concatenate([probes.read(pixels[i:i+128]) for i in range(0, len(idx), 128)])
    starts = probes.read(film[2*idx+23])
    exact(starts, data["before"][idx], "visible original layout")
    choice, arrivals = choose(starts, decoded)
    exact(choice, saved["chosen"], "chosen directions")
    exact(arrivals, saved["arrival"], "chosen arrival times")
    taught = choice >= 0
    lessons = check.load(out/"lessons.npz")
    exact(lessons["ticks"], idx[taught]+1, "lesson decisions")
    check.close_pixels(lessons["forecast"], data["policy"][idx[taught]], "lesson student")
    lamp_losses(lessons["forecast"], choice[taught], lamp[taught], lessons["loss"])
    return idx, moves, choice, arrivals


def training(out, data, film, resume, codec, net):
    work = check.load(out/"learning.npz")
    exact(work["valid"], prior.targets(data), "real targets")
    exact(work["ticks"], np.array(AUDIT), "training audit times")
    for t, window in zip(AUDIT, work["windows"], strict=True):
        exact(window, prior.clip(film, t), "training window")
    for name in ("losses", "disagreement"):
        x = array(work[name], (STOP-START, 2), np.float32, name)
        require(np.isfinite(x).all() and (x >= 0).all(), "Invalid "+name)
    for t in (START, 12500, 23500):
        pair = resume if t == START else mentor.optimizer(out, t)
        j = t-START
        inputs = np.stack([film[2*t+k:2*t+k+24] for k in range(2)])
        predicted, _ = check.predict(codec, net, pair[0], inputs)
        check.close_pixels(predicted[:, 0], np.stack([data["policy"][t], data["outcome"][t]]), "student")
        target = np.stack([work["losses"][j], work["disagreement"][j]])
        actual = mentor.paired_loss(codec, net, pair, prior.clip(film, t+1), work["valid"][j])
        np.testing.assert_allclose(actual, target, atol=2e-6, rtol=.003)
    for final, saved in zip(mentor.optimizer(out, STOP), mentor.weights(out, STOP), strict=True):
        exact(final, saved, "final optimizer weights")


def advice(data, distances, index, moves, choice, arrival):
    """Offline simulator checks use the selected prefix only, even on earlier true arrivals."""
    ids = np.flatnonzero(choice >= 0)
    i = index[ids]
    actions = moves[ids, choice[ids]]
    start = data["before"][i]
    d = distances[data["game"][i]]
    rows = np.arange(len(i))
    baseline = d[rows, start[:, 0]]
    acted = d[rows, data["actual"][i, 0]] < baseline
    state = start
    success = np.zeros(len(i), bool)
    for j, a in enumerate(actions.T):
        state = maze.step(state, a)[0]
        if not j:
            optimal = d[rows, state[:, 0]] < baseline
        success |= (arrival[ids] == j+1) & (state[:, 0] == state[:, 1])
    same = actions[:, 0] == data["actions"][i]
    result = dict(eligible=len(index), lessons=len(ids))
    for k, use in (("same", same), ("different", ~same), ("all", np.ones_like(same))):
        n = int(use.sum())
        actual = int(success[use].sum())
        good = int(optimal[use].sum())
        student = int(acted[use].sum())
        common = int((acted[use] & optimal[use]).sum())
        result[k] = dict(n=n, true=actual, false=n-actual, optimal=good, student_optimal=student,
                         better=good-common, worse=student-common, both=common, neither=n-good-student+common,
                         true_optimal=int((success & optimal)[use].sum()))
    return result


def live_scores(data, distances, spans):
    wall = maze.step(data["before"], data["actions"])[2]
    counts = periods(prior.live_scores(data, wall, distances, spans)["blocks"])[1]
    stops = np.flatnonzero(data["hit"] | data["timeout"])
    ids = stops[stops >= START]
    solved = data["hit"][ids]
    shortest = solved & (spans[data["game"][ids]] == data["step"][ids])
    return counts, (data["game"][ids], ids+1, solved, shortest)


def common(a, b):
    n = min(len(a[0]), len(b[0]))
    exact(a[0][:n], b[0][:n], "matched maze IDs")
    return dict(first_game=int(a[0][0])+1, last_game=int(a[0][n-1])+1, count=n,
                decisions=[int(x[1][n-1]-START) for x in (a, b)],
                solved=live.paired(a[2][:n], b[2][:n]), shortest=live.paired(a[3][:n], b[3][:n]))


def held(out, previous, reference, old, ref, vision):
    probes.verify(out/"Student", vision, 1000000+STOP)
    held_starts = check.load(out/"Student/eval/probes.npz")["starts"]
    flags, scores = {}, {}
    for label, path, files, t in (("start", previous, old, START), ("control", reference, ref, STOP),
                                  ("lessons", out, None, STOP)):
        folder = f"Student/eval/{1000000+t}/"
        names = ["Student/eval/probes.npz", folder+"predictions.npz", folder+"summary.json"]
        cases, pred, summary = [verified(path, files, f) if files else path/f for f in names]
        with np.load(cases, allow_pickle=False) as z:
            exact(z["starts"], held_starts, "same open starts")
        flags[label], row = prior.held_record(held_starts, pred, json.loads(summary.read_text()), t)
        scores[label] = {k: v for k, v in row.items() if k not in ("updates", "paired", "retained")}
    paired = {k: live.paired(x, flags["lessons"][k]) for k, x in flags["control"].items()}
    net = {k: v["gain"]-v["lost"] for k, v in paired.items()}
    return dict(held=scores, paired=paired, near_tie=abs(net["shortest"]) < 3,
                promising=net["shortest"] >= 3 and net["wall"] >= 0 and net["solved"] >= 0)


@torch.inference_mode()
def verify(out, previous, reference, vision):
    old = manifest(previous, prior.PREVIOUS)
    ref = manifest(reference, REFERENCE)
    cfg = json.loads(verified(reference, ref, "config.json").read_text())
    cfg.update(ticks=[STOP], n=STOP, reference=REFERENCE,
               dream_seed=48601, command_weight=4/22, dream_teacher=START)
    actual = json.loads((out/"config.json").read_text())
    require(actual == cfg, "Unexpected training configuration")
    resume = prior.restore(previous, old, reference)
    plan = check.load(out/"mazes.npz")
    for key, v in check.load(verified(reference, ref, "mazes.npz")).items():
        exact(plan[key], v, "training schedule "+key)
    distances, spans = maze.lengths(plan["starts"])
    data = check.load(out/"Student.npz")
    array(data["actions"], (STOP,), np.int8, "duration")
    prior.prefix(data, check.load(verified(previous, old, "Student.npz")))
    film, _ = live.reconstruct(plan, data)
    codec, net = initial(vision, "cpu")
    training(out, data, film, resume, codec, net)
    print("Verified live observations, proposals, training windows, clocks and sampled losses", flush=True)
    choices = dream_check(out, data, plan, film, resume[1], codec, net)
    del film, codec, net
    guidance = advice(data, distances, *choices)
    prefix = int(choices[0][choices[2] >= 0][0]+1) if guidance["lessons"] else STOP
    actual, played = live_scores(data, distances, spans)
    with np.load(verified(reference, ref, "Student.npz"), allow_pickle=False) as saved:
        control = {}
        for k in ("actions", "before", "actual", "game", "step", "hit", "timeout", "policy", "outcome"):
            value = saved[k]
            exact(value[:prefix], data[k][:prefix], "common prefix "+k)
            if k != "policy":
                control[k] = value[:STOP].copy()
    del data, value
    baseline, games = live_scores(control, distances, spans)
    del control
    report = held(out, previous, reference, old, ref, vision)
    report.update(advice=guidance, live=dict(control=baseline, lessons=actual), common=common(games, played))
    saved = json.loads((out/"summary.json").read_text())
    for key, result in report.items():
        require(result == saved[key], "Incorrect summary "+key)
    print("Verified all decisions through first lesson", prefix, "and all advice, live and open scores")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "reference", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
