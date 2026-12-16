"""Recount the scripted court camera forecasts, blind pairs and position decisions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import court_check as Q
import long_clip_check as C
import wm_measures as W


STEPS = tuple(range(70000, 120001, 10000))
TICKS = (1, 8, 16, 32, 64, 100)
BRANCH_TICKS = (1, 8)
ARMS = ("Given", "Silent", "Hidden")


def script(length, seed):
    """Replay the draws independently, with the initial observation always stationary."""
    rng = np.random.default_rng(seed)
    directions = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (-1, 1), (1, -1)]
    moves = [(0, 0)]
    while len(moves) < length:
        duration = int(rng.integers(4, 17))
        cmd = (0, 0)
        if rng.integers(4) != 0:
            dx, dy = directions[rng.integers(8)]
            speed = 1 if dx and dy else int(rng.integers(1, 3))
            cmd = (dx * speed, dy * speed)
        moves.extend([cmd] * duration)
    return np.asarray(moves[:length], dtype=np.int64)


def training(out):
    env = Q.training({"Given": out, "Silent": out}, archive=None)
    for seed in (1, 2):
        initial = None
        commands = script(120008, [seed, 183])
        latest = np.arange(120000 - 31)[:, None]
        previous = np.random.default_rng([seed, 0x147]).integers(latest + 1, size=(len(latest), 7))
        replay = hashlib.sha256(np.c_[latest, previous].astype("<i8")).hexdigest()
        for arm in ("Given", "Silent"):
            run = out / f"{arm}_s{seed}"
            # Also compare the command embeddings, absent in Eight's reference state.
            state = torch.load(run / "ckpt_00000000.pt", map_location="cpu", weights_only=True)["state"]
            if initial is not None:
                torch.testing.assert_close(state, initial, rtol=0, atol=0, msg=str(run))
            initial = state
            np.testing.assert_array_equal(np.load(run / "commands.npy"), commands, err_msg=str(run))
            np.testing.assert_equal((run / "replay.sha256").read_text().strip(), replay, err_msg=str(run))
    return env


def measure(a, available, branch=False, blind=False):
    """Pool paired predictions for positions. Count eligible starts only once."""
    prefix = "branch_" if branch else ""
    dist, found = a[prefix + "dist"], a[prefix + "found"]
    sq = a[prefix + "sq"]
    shape = (2,) + available.shape if branch else available.shape
    np.testing.assert_equal(dist.shape, shape)
    np.testing.assert_equal(found.shape, shape)
    np.testing.assert_equal(sq.shape, shape[:-3] + shape[-2:])
    np.testing.assert_array_equal(np.isnan(dist), ~np.broadcast_to(available, shape))
    if found.dtype != bool or (found & np.isnan(dist)).any() or np.isinf(dist).any() or (dist < 0).any():
        raise ValueError(f"Invalid {prefix}position readings")
    if not np.isfinite(sq).all() or (sq < 0).any():
        raise ValueError(f"Invalid {prefix}pixel errors")
    if branch:
        # [direction, kind, start, tick] -> [kind, direction * start, tick]
        dist, found = (x.swapaxes(0, 1).reshape(2, -1, shape[-1]) for x in (dist, found))
    held = W.hold_summary(dist, found, a["kinds"])
    row = dict(ball=held["ball"]["held"], paddle=held["paddle"]["held"],
               lost=held["ball"]["lost"], second_lost=held["paddle"]["lost"],
               n=available[0].sum(0), rmse=[W.rmse(x, x.size * 4096) for x in np.moveaxis(sq, -1, 0)])
    if branch:
        other = a["branch_other_sq"]
        if other.shape != sq.shape or not np.isfinite(other).all() or (other < 0).any():
            raise ValueError("Invalid opposite camera errors")
        credit = .5 + .5 * np.sign(other.astype(float) - sq)
        if blind:
            np.testing.assert_array_equal(other, sq[::-1])
            np.testing.assert_array_equal(credit.sum(0), np.ones_like(sq[0]))
        row.update(own=credit.mean((0, 1)), tie=(other == sq).mean((0, 1)))
    return row


def recount(out, env, summary):
    for key, expected in (("ticks", TICKS), ("branch_ticks", BRANCH_TICKS), ("steps", STEPS)):
        np.testing.assert_array_equal(summary[key], expected)
    shape = (len(C.EXAMS), 2, len(STEPS))
    hits = {arm: np.empty((*shape, 2), dtype=int) for arm in ARMS}
    totals = np.empty((len(C.EXAMS), 2), dtype=int)
    for i, (name, seed) in enumerate(C.EXAMS.items()):
        exam = W.Exam(env, seed=seed)
        mark = hashlib.sha256(exam.frames).hexdigest()[:16]
        inputs = Q.fixed_inputs(exam, TICKS)
        available = inputs["available"]
        totals[i] = available[0].sum(0)[1:3]
        fixed = {key: inputs[key] for key in ("e", "s", "kinds", "ticks")}
        fixed["branch_ticks"] = BRANCH_TICKS
        fixed["moves"] = np.stack([script(exam.T, [seed, c, 183]) for c in range(exam.E)])
        for arm in ARMS:
            for j in range(2):
                label = f"{arm}_s{j+1}"
                run = f"Given_s{j+1}" if arm == "Hidden" else label
                meta = dict(domain="court", life=label, run=run, training_seed=j+1, exam=name, seed=seed,
                            frames=mark, commands=arm == "Given", starts=256,
                            ticks=list(TICKS), branch_ticks=list(BRANCH_TICKS))
                for k, step in enumerate(STEPS):
                    path = out / "exams" / name / f"{label}_{step}"
                    a, _ = Q.record(path, dict(meta, step=step), fixed)
                    ordinary = measure(a, available)
                    paired = measure(a, available[..., :2], branch=True, blind=arm != "Given")
                    for prefix, row in (("", ordinary), ("branch_", paired)):
                        for key, value in row.items():
                            saved = summary[f"{arm}_{prefix}{key}"]
                            np.testing.assert_equal(saved.shape, shape + np.shape(value))
                            np.testing.assert_allclose(saved[i, j, k], value, rtol=0, atol=1e-12,
                                                       err_msg=f"{path} {prefix}{key}")
                    hits[arm][i, j, k] = np.rint(totals[i] * ordinary["ball"][1:3])
        print(f"{name} ({mark}) verified {len(ARMS) * 2 * len(STEPS)} camera records")
    return hits, totals


def check(out):
    out = Path(out)
    env = training(out)
    with np.load(out / "camera.npz") as f:
        hits, totals = recount(out, env, dict(f))
    decisions = json.loads((out / "decisions.json").read_text())
    Q.compare(hits, totals, ["Given:Silent", "Given:Hidden"], decisions)
    print("Verified camera scripts, replay, both blind controls and paired decisions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    check(p.parse_args().out)
