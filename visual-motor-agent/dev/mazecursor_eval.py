"""Task 00463. Eight commands without feedback, fresh decisions and retention."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from correction_model import check_base
import eight
import eight_eval as probe
import eightlong_eval as previous
from folio_eval import archive
import mazecursor as maze
from mazecursor_train import CHECKS as TICKS, PARENT
from priming_audit import require
from ratecontrol_check import manifest, verified
from salience import WIDTH
from stream_live import save
from visionloop_objects import classify

PREFIXES = ("teacher", "exact", "joint", "optimal", "own", "route")


def decode(pixels):
    """Read all 36 tiles. A missing, extra or tied object cannot earn exact credit."""
    labels = classify(pixels.reshape(-1, 4, 64, 64)).reshape(*pixels.shape[:-2], 36)

    def locate(mask):
        n = mask.sum(-1)
        return np.where(n == 1, mask.argmax(-1), np.where(n, -2, -1))

    walls = (labels == 4) @ (1 << np.arange(36, dtype=np.int64))
    states = np.stack([locate(np.isin(labels, (1, 3))), locate(np.isin(labels, (2, 3))), walls], -1)
    states[(labels == 5).any(-1)] = -3
    return states


def trace(starts, commands):
    """Execute a proposed sequence. Compare every action to the distance at its own origin."""
    n, steps = commands.shape
    after = np.full((n, steps, 3), -1, np.int64)
    optimal = np.zeros_like(commands, bool)
    hit = np.zeros(n, np.int16)
    initial, final = np.empty((2, n), np.int64)
    for i, (c, g, mask) in enumerate(starts):
        d = maze.distances(g, mask)
        require(d[c] >= 0, "Unreachable target")
        initial[i] = d[c]
        for j, a in enumerate(commands[i]):
            require(0 <= a < 5, "Missing or invalid command")
            dest = maze.move(c, a, mask)
            after[i, j] = dest, g, mask
            clicked = c == g and a == 4
            optimal[i, j] = clicked or d[dest] == d[c]-1
            c = dest
            if clicked:
                hit[i] = j+1
                require((commands[i, j+1:] == -1).all(), "Commands after a successful click")
                break
        final[i] = d[c]
    return after, optimal, hit, initial, final


def opening(starts, pixels):
    """No target can refresh during the eight frames, even on a shortest route."""
    require(pixels.shape == (len(starts), 8, 64, 64), "Expected one eight-step forecast")
    predicted = eight.actions(pixels)
    proposed, optimal, hit, lengths, _ = trace(starts, predicted)
    require((lengths >= 8).all() and not hit.any(), "Too short for an eight-move test")
    return dict(forecast=pixels, predicted=predicted, decoded=decode(pixels),
                proposed=proposed, optimal=optimal)


def rollout(data, predict):
    """Only the first action is executed. Append the true board and its speckled light."""
    starts, history, lights = data["starts"], data["history"].copy(), data["lights"]
    n, limit = lights.shape[:2]
    live = np.zeros((n, limit, 64, 64), np.uint8)
    actions = np.full((n, limit), -1, np.int8)
    after = np.full((n, limit, 3), -1, np.int64)
    hit = np.zeros(n, np.int16)
    inputs = hashlib.sha256()
    for t in range(limit):
        alive = np.flatnonzero(hit == 0)
        if not len(alive):
            break
        batch = np.ascontiguousarray(history[alive])
        inputs.update(batch)
        pixels = predict(batch)
        require(pixels.shape == (len(alive), 8, 64, 64), "Invalid live forecast")
        if t == 0:
            first = opening(starts, pixels)
        live[alive, t] = pixels[:, 0]
        actions[alive, t] = eight.actions(pixels[:, 0])
        history[alive, :-1] = batch[:, 1:]
        for i in alive:
            c, g, mask = starts[i] if t == 0 else after[i, t-1]
            a = actions[i, t]
            after[i, t] = maze.move(c, a, mask), g, mask
            if a == 4 and c == g:
                hit[i] = t+1
            else:
                history[i, -1] = maze.frame(after[i, t], a, lights[i, t])
    return dict(first, starts=starts, live=live, actions=actions, after=after, hit=hit,
                history_sha256=np.array(inputs.hexdigest()), recovery=predict(data["recovery"]))


def target(data):
    lights = data["lights"][:, :8]
    images = np.empty((*data["teacher"].shape, 64, 64), np.uint8)
    for index in np.ndindex(data["teacher"].shape):
        images[index] = maze.frame(data["future"][index], data["teacher"][index], lights[index])
    return images


def parent_file(parent, key):
    return verified(parent, manifest(parent, PARENT), key)


def weights(out, parent, t):
    require(t in TICKS, "Unexpected checkpoint")
    key = f"demo/weights/{t}.npy"
    path = parent_file(parent, key) if t == TICKS[0] else out/key
    w = np.load(path, allow_pickle=False)
    require(w.dtype == np.float32 and w.shape == (WIDTH,) and np.isfinite(w).all(), "Bad predictor")
    return w


def control(parent, rows):
    saved = probe.load(parent_file(parent, f"eval/demo_{TICKS[0]}.npz"))
    require(rows.keys() == saved.keys(), "Unexpected vm447 fields")
    for k, a in saved.items():
        np.testing.assert_array_equal(rows[k], a, strict=True, err_msg=f"vm447 mismatch in {k}")


@torch.inference_mode()
def evaluate(out, parent, old, vision, tick=None):
    torch.use_deterministic_algorithms(True)
    dest = out/"eval"
    dest.mkdir(exist_ok=True, parents=True)
    codec, net = eight.initial(vision, "cuda")
    fixed = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    require(not any(m.training or any(p.requires_grad for p in m.parameters()) for m in (codec, net)),
            "Expected frozen evaluation")
    data = probe.load(out/"probes.npz")
    prior = probe.load(previous.parent_file(old, "eval/probes.npz"))
    history = probe.initial_history(prior)

    def predict(images):
        return np.concatenate([eight.forecast(codec, net, x.cuda()).cpu().numpy()
                               for x in torch.from_numpy(images).split(64)])

    for t in TICKS if tick is None else (tick,):
        w = weights(out, parent, t)
        vector_to_parameters(torch.from_numpy(w).cuda(), net.parameters())
        earlier = previous.games(prior, history, predict)
        earlier["weights_sha256"] = np.array(hashlib.sha256(w).hexdigest())
        if t == TICKS[0]:
            control(parent, earlier)
            images = target(data)
            frames = torch.cat([codec.paint(codec.codes(x.cuda())) for x in torch.from_numpy(images).split(64)])
            require(torch.isfinite(frames).all().item(), "Nonfinite reconstruction")
            ceiling = (255*frames).round().clamp(0, 255).byte().cpu().numpy()
            save(dest/"vision.npz", dict(target=images, ceiling=ceiling))
        rows = rollout(data, predict)
        rows["weights_sha256"] = earlier["weights_sha256"]
        check_base(codec, fixed)
        np.testing.assert_array_equal(parameters_to_vector(net.parameters()).cpu().numpy(), w, strict=True)
        save(dest/f"old_{t}.npz", earlier)
        save(dest/f"demo_{t}.npz", rows)
        print(t, "eight optimal moves", rows["optimal"].all(1).sum(),
              "frozen clicks", (rows["hit"] > 0).sum(), flush=True)


def horizons(data, rows):
    """Teacher agreement and any shortest path have distinct command and joint scores."""
    teacher = rows["predicted"] == data["teacher"]
    match = rows["decoded"] == data["future"]
    exact = match.all(-1)
    own = (rows["decoded"] == rows["proposed"]).all(-1)
    marks = dict(teacher=teacher, cursor=match[..., 0], goal=match[..., 1], walls=match[..., 2],
                 exact=exact, joint=teacher & exact, optimal=rows["optimal"], own=own,
                 route=rows["optimal"] & own)
    for k in PREFIXES:
        marks[k+"_prefix"] = np.logical_and.accumulate(marks[k], axis=1)
    return marks


def play(rows):
    """Per-game counts. A stationary false click is a stall. A successful click ends play."""
    starts, a = rows["starts"], rows["actions"]
    after, optimal, hit, initial, final = trace(starts, a)
    np.testing.assert_array_equal(rows["after"], after, strict=True)
    np.testing.assert_array_equal(rows["hit"], hit, strict=True)
    active = a >= 0
    np.testing.assert_array_equal(eight.actions(rows["live"])[active], a[active], strict=True)
    require(not rows["live"][~active].any(), "Expected zero padding")
    c = np.concatenate([starts[:, :1], after[..., 0]], 1)
    blocked = active & (a != 4) & (np.diff(c, axis=1) == 0)
    misses = (a == 4) & (c[:, :-1] != starts[:, 1:2])
    stalls = blocked | misses
    return dict(clicks=hit > 0, reached=(c == starts[:, 1:2]).any(1), shortest=hit == initial+1,
                excess=np.where(hit > 0, hit-initial-1, 0), decisions=active.sum(1),
                stalls=stalls.sum(1), stalled=stalls.any(1), blocked=blocked.sum(1), misses=misses.sum(1),
                optimal=optimal.sum(1), start_distance=initial, end_distance=final, reduction=initial-final)


def recovery(data, rows):
    """The first decision immediately following a demonstrated failed move."""
    starts = data["recovery_starts"]
    failed = eight.actions(data["recovery"][:, -1])
    blocked, _, _, _, _ = trace(starts, failed[:, None])
    require((failed != 4).all() and (blocked[:, 0] == starts).all(), "Missing blocked move")
    a = eight.actions(rows["recovery"][:, 0])
    after, optimal, hit, _, _ = trace(starts, a[:, None])
    moved = after[:, 0, 0] != starts[:, 0]
    teacher = np.array([maze.teacher(*s) for s in starts])
    return dict(optimal=optimal[:, 0], teacher=a == teacher, moved=moved, repeat=a == failed,
                blocked=(a != 4) & ~moved, misses=(a == 4) & (hit == 0))


def score(data, rows):
    np.testing.assert_array_equal(data["starts"], rows["starts"], strict=True)
    np.testing.assert_array_equal(rows["forecast"][:, 0], rows["live"][:, 0], strict=True)
    for k, value in opening(data["starts"], rows["forecast"]).items():
        np.testing.assert_array_equal(rows[k], value, strict=True, err_msg=k)
    return dict(horizons=horizons(data, rows), play=play(rows), recovery=recovery(data, rows))


def counts(marks, group):
    return {name: values[group].sum(0).tolist() for name, values in marks.items()}


def paired_marks(marks):
    return dict(clicks=marks["play"]["clicks"], shortest=marks["play"]["shortest"],
                recovery=marks["recovery"]["optimal"],
                **{k+"_prefix": marks["horizons"][k+"_prefix"] for k in PREFIXES})


def summarize(marks, baseline):
    lengths = marks["play"]["start_distance"]
    np.testing.assert_array_equal(lengths, baseline["play"]["start_distance"])
    groups = dict(all=np.ones(len(lengths), bool))
    for low, high in maze.BANDS:
        groups[f"{low}-{high}"] = (lengths >= low) & (lengths <= high)
    left, right = paired_marks(baseline), paired_marks(marks)
    demo, paired = {}, {}
    for band, keep in groups.items():
        demo[band] = dict(games=int(keep.sum()), **{k: counts(v, keep) for k, v in marks.items()})
        paired[band] = {k: previous.changes(left[k][keep], v[keep], np.ones_like(v[keep]))
                        for k, v in right.items()}
    return demo, paired


def scores(out, parent, old):
    dest = out/"eval"
    data = probe.load(out/"probes.npz")
    prior = probe.load(previous.parent_file(old, "eval/probes.npz"))
    vision = probe.load(dest/"vision.npz")
    np.testing.assert_array_equal(vision["target"], target(data), strict=True)
    np.testing.assert_array_equal(decode(vision["target"]), data["future"], strict=True)
    np.testing.assert_array_equal(eight.actions(vision["target"]), data["teacher"], strict=True)
    truth = opening(data["starts"], vision["target"])
    np.testing.assert_array_equal(truth["proposed"], data["future"], strict=True)
    require(truth["optimal"].all(), "Nonoptimal demonstration")
    ceiling = horizons(data, opening(data["starts"], vision["ceiling"]))
    summary = dict(ceiling=counts(ceiling, slice(None)), demo={}, paired={}, retention={})
    for t in TICKS:
        key = str(t)
        rows = probe.load(dest/f"demo_{t}.npz")
        earlier = probe.load(dest/f"old_{t}.npz")
        digest = hashlib.sha256(weights(out, parent, t)).hexdigest()
        require(all(str(r["weights_sha256"]) == digest for r in (rows, earlier)), "Checkpoint changed")
        np.testing.assert_array_equal(earlier["starts"], prior["starts"], strict=True)
        np.testing.assert_array_equal(eight.actions(earlier["forecast"]), earlier["predicted"], strict=True)
        np.testing.assert_array_equal(probe.decode(earlier["forecast"]), earlier["decoded"], strict=True)
        marks = score(data, rows)
        if t == TICKS[0]:
            baseline = marks
            control(parent, earlier)
        demo, paired = summarize(marks, baseline)
        require(demo["all"]["games"] == 288 and all(demo[k]["games"] == 96 for k in demo if k != "all"),
                "Unbalanced evaluation")
        summary["demo"][key], summary["paired"][key] = demo, paired
        summary["retention"][key] = probe.score(prior, earlier)
        print(t, "optimal prefixes", demo["all"]["horizons"]["optimal_prefix"],
              "frozen clicks", demo["all"]["play"]["clicks"], flush=True)
    archive(dest/"summary.json", summary, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "old"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--vision", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tick", type=int, choices=TICKS)
    mode.add_argument("--scores", action="store_true")
    args = parser.parse_args()
    if args.scores:
        scores(args.out, args.parent, args.old)
    else:
        require(args.vision is not None, "Pass --vision for vm444 Moving")
        evaluate(args.out, args.parent, args.old, args.vision, args.tick)
