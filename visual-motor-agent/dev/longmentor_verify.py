"""Task 480. Replay the continued student's observations and verify both frozen predictors."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import eight_verify as check
import livemaze as live
import livemaze_verify as prior
import mazecursor_verify as world
import mazementor_verify as mentor
from paired_check import readout
import paired_verify as test
from pairedbase import initial
from priming_audit import require
from ratecontrol_check import exact, manifest, verified


PREVIOUS = "4c3d5df0c11cf542f51acb77c6d5b1c3440152df1a5d1e5299131a538358efe9"
# Ordered int64 triples generated with Random(47801), 46,841 excluded walls and no repeats.
STARTS = "26531fa0d665bc7080fbeaa69e2cff20af1e587273fb7bee6d22e233a9ffb5dc"
BEGIN, END = 12000, 60000
NEW = (24000, 36000, 48000, END)
AUDIT = (12001, 12002, 12006, 12500, 24000, 36000, 48000, 59500, END)


def schedule(plan, control, omitted):
    old = check.load(verified(control, manifest(control, mentor.CONTROL), "mazes.npz"))
    for key in ("starts", "lights"):
        exact(plan[key][:len(old[key])], old[key], "vm463 "+key)
    starts = plan["starts"]
    require(starts.shape == (6667, 3) and check.digest(starts) == STARTS, "Changed maze order")
    masks = set(starts[:, 2])
    require(len(omitted) == 46841 and len(masks) == len(starts) and masks.isdisjoint(omitted),
            "Repeated, held or demonstration maze")
    exact(starts[1:, 0], starts[:-1, 1], "Next cursor at preceding goal")
    lamps = check.lights(len(starts)*32, 47802, 4).reshape(len(starts), 32, 8, 8)
    exact(plan["lights"], lamps, "Extended lamp textures")
    return world.lengths(starts)


def prefix(data, old, n=BEGIN):
    """Compare every archived event and forecast. Whole-stream hashes change with length."""
    require(set(data) == set(old), "Changed live fields")
    for key, values in old.items():
        if key not in ("histories", "frames"):
            exact(data[key][:n], values, "Earlier live events "+key)
    exact(data["before"][n], old["after"][-1], "Cursor and maze on resume")
    ended = bool(old["hit"][-1] or old["timeout"][-1])
    require(data["game"][n] == old["game"][-1]+int(ended), "Wrong resumed maze")
    expected = 0 if ended else old["step"][-1]+1
    require(data["step"][n] == expected, "Restarted partial game")


def targets(data, begin=BEGIN):
    """Mature the next pair of forecasts, including incomplete windows from before the join."""
    stop = data["hit"] | data["timeout"]
    return readout(np.zeros(len(stop), bool), stop)[begin-16:]


def clip(film, tick):
    # At decision tick, use 16 preceding command/result pairs and the current command.
    return film[2*tick-10:2*tick+23]


def training(out, data, film):
    work = check.load(out/"learning.npz")
    exact(work["valid"], targets(data), "Censored labels across handover")
    exact(work["ticks"], np.array(AUDIT), "Training audit schedule")
    for t, images in zip(work["ticks"], work["windows"], strict=True):
        exact(images, clip(film, t), "Window at "+str(t))
    for name in ("losses", "disagreement"):
        x = work[name]
        require(x.shape == (END-BEGIN, 2) and x.dtype == np.float32 and np.isfinite(x).all()
                and (x >= 0).all(), "Invalid "+name)
    for arm, state, saved in zip(mentor.ARMS, mentor.optimizer(out, END), mentor.weights(out, END), strict=True):
        exact(state, saved, "Final "+arm)
    return work


def forecasts(out, vision, resume, data, film, work):
    """Predict decision t+1 from the optimizer or checkpoint immediately after t."""
    codec, net = initial(vision, "cpu")
    for t in (BEGIN, 12500, 24000, 36000, 48000, 59500):
        if t == BEGIN:
            pair = resume
        elif t in NEW:
            pair = mentor.weights(out, t)
        else:
            pair = mentor.optimizer(out, t)
        history = np.stack((film[2*t:2*t+24], film[2*t+1:2*t+25]))
        predicted, _ = check.predict(codec, net, pair[0], history)
        observed = np.stack((data["policy"][t], data["outcome"][t]))
        check.close_pixels(predicted[:, 0], observed, "Resumed student")
        i = t-BEGIN
        terms = mentor.paired_loss(codec, net, pair, clip(film, t+1), work["valid"][i])
        saved = np.stack((work["losses"][i], work["disagreement"][i]))
        np.testing.assert_allclose(terms, saved, atol=2e-6, rtol=.003, err_msg=f"Decision {t+1}")
    print("Matched six sampled student forecasts, paired losses and teacher disagreements", flush=True)


def live_scores(data, wall, d, spans):
    """Count attempted moves at deadlines, excluding replacements from board accuracy."""
    action = data["actions"]
    n = len(action)
    game = data["game"]
    hit, timeout = data["hit"], data["timeout"]
    scored = ~(hit | timeout)
    start, end = data["before"][:, 0], data["actual"][:, 0]
    moved = start != end
    stalls = ~moved & ~hit
    repeat = np.zeros(n, bool)
    repeat[1:] = (stalls[1:] & stalls[:-1] & (action[1:] == action[:-1])
                  & (game[1:] == game[:-1]))
    correct = np.zeros(n, bool)
    for i in range(0, n, 1000):
        block = slice(i, i+1000)
        guesses = test.read(data["outcome"][block])
        correct[block] = (guesses == data["actual"][block]).all(1) & scored[block]
    flags = dict(clicks=hit, timeouts=timeout, shortest=hit & (data["step"] == spans[game]),
                 optimal=hit | (d[game, end] < d[game, start]), moved=moved, wall=wall,
                 edge=(action < 4) & ~moved & ~wall, misses=(action == 4) & ~hit,
                 stalls=stalls, repeated=repeat, scored=scored, exact=correct, changed=moved & scored,
                 changed_exact=moved & correct, wall_scored=wall & scored, wall_exact=wall & correct)

    def count(i, j):
        return dict(start=i+1, stop=j, commands=[int(np.sum(action[i:j] == k)) for k in range(5)],
                    **{name: int(x[i:j].sum()) for name, x in flags.items()})

    stops = np.flatnonzero(~scored)+1
    left = n-int(stops[-1]) if len(stops) else n
    return dict(**count(0, n), complete=len(stops), unfinished_steps=left,
                blocks=[count(i, min(n, i+1000)) for i in range(0, n, 1000)])


def retained(status):
    return all(status[field].sum() >= floor for field, floor in
               (("solved", 280), ("shortest", 231), ("wall", 356)))


def held_record(starts, predictions, scores, tick, initial=None):
    """Read the first predicted result for all five commands and score against actual moves."""
    _, span = world.lengths(starts)
    a = np.tile(np.arange(5), len(starts))
    before = np.repeat(starts, 5, axis=0)
    target, hit, wall = world.step(before, a)
    moved = target[:, 0] != before[:, 0]
    require(not hit.any() and moved.sum() == 562 and wall.sum() == 387, "Unexpected open probes")
    with np.load(predictions, allow_pickle=False) as rows:
        done = rows["hit"]
        predicted = test.read(rows["inserted"][:, :, 0]).reshape(-1, 3)
    right = (predicted == target).all(-1)
    status = dict(solved=done > 0, shortest=done == span+1, wall=right[wall], moved=right[moved],
                  edge=right[(a < 4) & ~moved & ~wall], missed=right[a == 4],
                  all_five=right.reshape(-1, 5).all(-1))
    baseline = status if initial is None else initial
    play = scores["play"]
    result = dict(updates=max(0, tick-16), **{k: int(v.sum()) for k, v in status.items()},
                  paired={k: prior.paired(baseline[k], v) for k, v in status.items()},
                  retained=retained(status), stalls=play["stalls"], decisions=play["decisions"],
                  exact=int(right.sum()), own=scores["inserted"]["own"]["exact"],
                  play_exact=play["exact"], play_scored=play["scored"])
    return status, result


def fixed(out, previous, files, parent, vision, rows):
    base = manifest(parent, live.PARENT)
    original = verified(parent, base, "eval/probes.npz")
    with np.load(original, allow_pickle=False) as probes:
        starts = probes["starts"]
    for arm in mentor.ARMS:
        folder = out/arm
        verified(folder, base, "eval/probes.npz")
        initial = None
        require(set(rows[arm]) == {str(t) for t in (0, BEGIN, *NEW)}, "Unexpected evaluation times")
        for t in (0, BEGIN, *NEW):
            index = 1000000+t
            run = f"eval/{index}"
            if t <= BEGIN:
                pred = verified(previous, files, f"{arm}/{run}/predictions.npz")
                summary = verified(previous, files, f"{arm}/{run}/summary.json")
                if t == 0:
                    verified(previous/arm, base, run+"/predictions.npz")
            else:
                test.verify(folder, vision, index)
                pred = folder/run/"predictions.npz"
                summary = folder/run/"summary.json"
            status, expected = held_record(starts, pred, json.loads(summary.read_text()), t, initial)
            if t == 0:
                initial = status
            require(expected == rows[arm][str(t)], f"Incorrect held counts for {arm} at {t}")
        print(arm, "checked vm464 references and four new frozen tests", flush=True)


def restore(previous, files, out):
    cfg = json.loads(verified(previous, files, "config.json").read_text())
    cfg.update(previous=PREVIOUS, n=END, start=BEGIN, resume_age=1011968, ticks=list(NEW))
    require(json.loads((out/"config.json").read_text()) == cfg, "Unexpected resumed configuration")
    verified(previous, files, "demo/optimizer/12000.npz")
    pair = mentor.optimizer(previous, BEGIN)
    for arm, x in zip(mentor.ARMS, pair, strict=True):
        path = verified(previous, files, arm+"/demo/weights/1012000.npy")
        exact(x, np.load(path, allow_pickle=False), "Restored "+arm)
    return pair


@torch.inference_mode()
def verify(out, previous, control, parent, first, vision):
    files = manifest(previous, PREVIOUS)
    plan = check.load(out/"mazes.npz")
    d, spans = schedule(plan, control, live.excluded(first, parent))
    resume = restore(previous, files, out)
    data = check.load(out/"Student.npz")
    require(data["actions"].shape == (END,), "Wrong total duration")
    prefix(data, check.load(verified(previous, files, "Student.npz")))
    film, wall = prior.reconstruct(plan, data)
    work = training(out, data, film)
    print("Matched extended schedule, vm464 prefix, all live histories, masks and audit windows", flush=True)
    forecasts(out, vision, resume, data, film, work)
    del film, work
    report = json.loads((out/"summary.json").read_text())
    require(live_scores(data, wall, d, spans) == report["played"], "Incorrect live counts")
    require(mentor.streak(data) == report["streak"], "Incorrect final action streak")
    del data
    print("Matched all 60 live blocks and closing streak", flush=True)
    fixed(out, previous, files, parent, vision, report["held"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "previous", "control", "parent", "first", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    verify(**vars(parser.parse_args()))
