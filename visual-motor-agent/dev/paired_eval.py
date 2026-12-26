"""Task 00467. Change only the command, then forecast its result without learning."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from correction_model import check_base
import eight
from folio_eval import archive
import mazecursor as maze
from mazecursor_eval import decode, trace
from paired import probes
from priming_audit import require
from salience import WIDTH
import square_world as strip
from stream_live import save

TICKS = (0, 25000, 50000, 100000, 250000, 500000)


def light(images, actions, lamps):
    """Leave the entire board untouched, including off-template imagined pixels."""
    out = images.copy()
    out[:, :16] = strip.boards()[0, 0, :16]
    for k, x in enumerate(strip.X):
        on = actions == k
        out[on, 4:12, x:x+8] = lamps[on]
    return out


def append(history, image):
    return np.concatenate((history[:, 1:], image[:, None]), axis=1)


def openings(data, predict):
    """Six separate inputs. The five new histories differ only on the last light."""
    history = data["history"]
    policy = predict(history)
    branches = []
    for k in range(5):
        issued = light(history[:, -1], np.full(len(history), k), data["lights"][:, 0])
        branches.append(predict(append(history, issued)))
    return dict(policy=policy, inserted=np.stack(branches, axis=1))


def imagine(data, first, predict, *, autonomous):
    """Append only a command and the model's raw result with that light restored."""
    history = data["history"]
    ids = np.arange(len(history))
    results = np.empty((len(history), 4, 64, 64), np.uint8)
    policies = np.empty_like(results) if autonomous else None
    for j in range(4):
        if autonomous:
            policies[:, j] = first["policy"][:, 0] if j == 0 else predict(history)[:, 0]
            a = eight.actions(policies[:, j])
        else:
            a = data["teacher"][:, j]
        lamps = data["lights"][:, j]
        command = light(history[:, -1], a, lamps)
        issued = append(history, command)
        # On step one the matching fresh forecast was already made for every possible action.
        results[:, j] = first["inserted"][ids, a, 0] if j == 0 else predict(issued)[:, 0]
        history = append(issued, light(results[:, j], a, lamps))
    return dict(free_policy=policies, free=results) if autonomous else dict(dream=results)


def navigate(data, first, predict):
    """Replan from real observations. Outcome predictions are recorded but never executed."""
    history, starts, lights = data["history"].copy(), data["starts"], data["lights"]
    n, limit = lights.shape[:2]
    policy = np.zeros((n, limit, 64, 64), np.uint8)
    results = np.zeros_like(policy)
    actions = np.full((n, limit), -1, np.int8)
    after = np.full((n, limit, 3), -1, np.int64)
    hit = np.zeros(n, np.int16)
    inputs = hashlib.sha256()
    for t in range(limit):
        ids = np.flatnonzero(hit == 0)
        if not len(ids):
            break
        batch = np.ascontiguousarray(history[ids])
        inputs.update(batch)
        policy[ids, t] = first["policy"][:, 0] if t == 0 else predict(batch)[:, 0]
        a = actions[ids, t] = eight.actions(policy[ids, t])
        lamps = lights[ids, t]
        issued = append(batch, light(batch[:, -1], a, lamps))
        inputs.update(issued)
        results[ids, t] = first["inserted"][ids, a, 0] if t == 0 else predict(issued)[:, 0]
        actual = np.empty_like(issued[:, -1])
        for j, i in enumerate(ids):
            c, g, walls = starts[i] if t == 0 else after[i, t-1]
            after[i, t] = maze.move(c, a[j], walls), g, walls
            if c == g and a[j] == 4:
                hit[i] = t+1
            actual[j] = maze.frame(after[i, t], a[j], lamps[j])
        history[ids] = append(issued, actual)
    return dict(live_policy=policy, live=results, actions=actions, after=after, hit=hit,
                history_sha256=np.array(inputs.hexdigest()))


def forecasts(data, predict):
    rows = openings(data, predict)
    rows.update(imagine(data, rows, predict, autonomous=False))
    rows.update(imagine(data, rows, predict, autonomous=True))
    rows.update(navigate(data, rows, predict))
    return rows


def boards(frames):
    """The template reader groups four frames. Pad only for a partial last group."""
    flat = frames.reshape(-1, 64, 64)
    if len(flat) % 4:
        flat = np.pad(flat, ((0, -len(flat) % 4), (0, 0), (0, 0)))
    return decode(flat)[:frames.size//4096].reshape(*frames.shape[:-2], 3)


def interventions(data, rows):
    """Score all five consequences and two predictions that ignore the intervention."""
    start = data["starts"]
    n = len(start)
    ids = np.arange(n)
    actions = np.tile(np.arange(5, dtype=np.int8), (n, 1))
    expected, optimal, hit, _, _ = trace(np.repeat(start, 5, axis=0), actions.reshape(-1, 1))
    require(not hit.any(), "Initial interventions must not refresh the scene")
    expected = expected.reshape(n, 5, 3)
    optimal = optimal.reshape(n, 5)
    changed = expected[:, :, 0] != start[:, :1]
    missed = actions == 4
    blocked = ~changed & ~missed
    teacher = actions == data["teacher"][:, :1]
    policy = rows["policy"]
    own = eight.actions(policy[:, 0])
    old = (boards(policy[:, 0]) == start).all(-1)
    equal = teacher[ids, own]
    first = dict(teacher=int(equal.sum()), optimal=int(optimal[ids, own].sum()),
                 changed=int(changed[ids, own].sum()), blocked=int(blocked[ids, own].sum()),
                 misses=int(missed[ids, own].sum()), exact=int(old.sum()), joint=int((old & equal).sum()))
    results = rows["inserted"][:, :, 0]
    same = boards(results) == expected
    exact = same.all(-1)
    correct = eight.actions(results) == actions
    joint = exact & correct
    # The unconditioned second frame is one fixed guess shared by all five commands.
    fixed = (boards(policy[:, 1])[:, None] == expected).all(-1)
    marks = dict(exact=exact, cursor=same[:, :, 0], goal=same[:, :, 1], walls=same[:, :, 2],
                 command=correct, joint=joint, copy=~changed, fixed=fixed)
    masks = dict(all=np.ones_like(changed), changed=changed, blocked=blocked, misses=missed,
                 teacher=teacher, other=~teacher, own=actions == own[:, None])
    masks.update({name: actions == i for i, name in enumerate(strip.COMMANDS)})
    groups = {k: dict(count=int(mask.sum()), **{s: int((v & mask).sum()) for s, v in marks.items()})
              for k, mask in masks.items()}
    return dict(policy=first, inserted=groups, all_five=int(exact.all(1).sum()),
                joint_five=int(joint.all(1).sum()), command_five=int(correct.all(1).sum()))


def path(data, actions, pixels):
    """Compare four raw results with the consequences of the actual command sequence."""
    expected, optimal, hit, _, _ = trace(data["starts"], actions)
    require(not hit.any(), "Unexpected refresh during imagination")
    exact = (boards(pixels) == expected).all(-1)
    command = eight.actions(pixels) == actions
    flags = dict(teacher=actions == data["teacher"][:, :4], optimal=optimal,
                 exact=exact, command=command, joint=exact & command)
    prefixes = {k+"_prefix": np.logical_and.accumulate(v, axis=1) for k, v in flags.items()}
    return {k: v.sum(0).tolist() for k, v in {**flags, **prefixes}.items()}


def play(data, rows):
    """Do score the successful click for navigation. Its unpredictable new board is excluded."""
    start, a = data["starts"], rows["actions"]
    after, optimal, hit, lengths, _ = trace(start, a)
    np.testing.assert_array_equal(rows["after"], after, strict=True)
    np.testing.assert_array_equal(rows["hit"], hit, strict=True)
    active = a >= 0
    np.testing.assert_array_equal(eight.actions(rows["live_policy"])[active], a[active], strict=True)
    require(not rows["live"][~active].any() and not rows["live_policy"][~active].any(),
            "Unexpected forecast after success")
    scored = active & (np.arange(1, a.shape[1]+1) != hit[:, None])
    cells = np.column_stack((start[:, 0], after[:, :, 0]))
    changed = scored & (np.diff(cells) != 0)
    misses = scored & (a == 4)
    blocked = scored & ~changed & ~misses
    stalls = blocked | misses
    exact = scored & (boards(rows["live"]) == after).all(-1)
    command = scored & (eight.actions(rows["live"]) == a)
    return dict(clicks=int((hit > 0).sum()), reached=int((cells == start[:, 1:2]).any(1).sum()),
                shortest=int((hit == lengths+1).sum()), excess=int((hit-lengths-1)[hit > 0].sum()),
                eight=int(optimal[:, :8].all(1).sum()), decisions=int(active.sum()),
                blocked=int(blocked.sum()), misses=int(misses.sum()), stalls=int(stalls.sum()),
                stalled=int(stalls.any(1).sum()), optimal=int(optimal.sum()), scored=int(scored.sum()),
                exact=int(exact.sum()), changed=int(changed.sum()), changed_exact=int((changed & exact).sum()),
                blocked_exact=int((blocked & exact).sum()), command=int(command.sum()),
                joint=int((exact & command).sum()))


def score(data, rows, tick):
    teacher = data["teacher"]
    future, optimal, _, lengths, _ = trace(data["starts"], teacher)
    require((lengths >= 8).all() and optimal.all(), "Expected shortest paths of at least eight moves")
    np.testing.assert_array_equal(data["future"], future, strict=True)
    np.testing.assert_array_equal(boards(data["history"][:, -1]), data["starts"], strict=True)
    ids = np.arange(len(teacher))
    first = rows["policy"][:, 0]
    own = rows["inserted"][ids, eight.actions(first), 0]
    np.testing.assert_array_equal(rows["dream"][:, 0], rows["inserted"][ids, teacher[:, 0], 0])
    for key in ("live", "free"):
        np.testing.assert_array_equal(rows[key+"_policy"][:, 0], first)
        np.testing.assert_array_equal(rows[key][:, 0], own)
    prior = rows["policy"]
    return dict(tick=tick, games=len(ids), **interventions(data, rows),
                dream=path(data, teacher[:, :4], rows["dream"]),
                free=path(data, eight.actions(rows["free_policy"]), rows["free"]),
                prior=path(data, eight.actions(prior[:, ::2]), prior[:, 1::2]), play=play(data, rows))


@torch.inference_mode()
def evaluate(out, vision, tick=None):
    from pairedbase import initial

    torch.use_deterministic_algorithms(True)
    codec, net = initial(vision, "cuda")
    fixed = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    require(all(not m.training and all(not p.requires_grad for p in m.parameters())
                for m in (codec, net)), "Expected frozen vm451 vision and predictor")
    data = probes()
    dest = out/"eval"
    dest.mkdir(parents=True, exist_ok=True)
    save(dest/"probes.npz", data)

    def predict(images):
        return np.concatenate([eight.forecast(codec, net, x.cuda()).cpu().numpy()
                               for x in torch.from_numpy(images).split(64)])

    for t in TICKS if tick is None else (tick,):
        weights = np.load(out/"demo"/"weights"/f"{t}.npy", allow_pickle=False)
        require(weights.dtype == np.float32 and weights.shape == (WIDTH,) and np.isfinite(weights).all(),
                "Invalid predictor weights")
        digest = hashlib.sha256(weights).hexdigest()
        require(t != 0 or digest == eight.RANDOM, "Random control changed")
        vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
        rows = forecasts(data, predict)
        check_base(codec, fixed)
        np.testing.assert_array_equal(parameters_to_vector(net.parameters()).cpu().numpy(), weights, strict=True)
        rows["weights_sha256"] = np.array(digest)
        report = score(data, rows, t)
        folder = dest/str(t)
        folder.mkdir(exist_ok=True)
        save(folder/"predictions.npz", rows)
        archive(folder/"summary.json", report, False)
        print(t, "all five", report["all_five"], "changed boards", report["inserted"]["changed"],
              "dream prefixes", report["dream"]["exact_prefix"], "clicks", report["play"]["clicks"],
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--tick", type=int, choices=TICKS)
    evaluate(**vars(parser.parse_args()))
