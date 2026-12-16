"""Independently recount the scripted court experiments and their paired comparisons.

Use the same --arms, --compare and --steps as the court tables. The archive
contains the historical Sequence run used for Single's court-only checkpoints.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

import forecast_check as F
import latent_wm as L
import long_clip_check as C
import wm_measures as W


TICKS = (8, 16, 32, 64, 100)


def settings(arm):
    if arm == "Single":
        # The historical court model uses Eight's config, including two_blocks=0.
        return ("Single", *F.settings("Eight")[1:])
    if arm in ("Given", "Silent"):
        return arm, "camera_wm", 1, dict(F.settings("Eight")[3], commands=int(arm == "Given"))
    return F.settings(arm)


def single_source(link, archive, seed):
    run = link.resolve(strict=True)
    if not link.is_symlink() or run.name != f"Sequence_s{seed}":
        raise ValueError(f"Expected a link to Sequence for {link}")
    if archive is not None and not run.samefile(archive / "exp_00170" / run.name):
        raise ValueError(f"{link} does not refer to vm-00170")
    return run


def check_prefix(run, stream):
    """Sequence logged cumulative errors. Ordinary lives logged each 1,000-tick interval."""
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    np.testing.assert_array_equal([row["step"] for row in rows], np.arange(1000, 240001, 1000))
    prefix = rows[:120]
    np.testing.assert_array_equal([row["court"]["ticks"] for row in prefix], np.arange(1000, 120001, 1000))
    np.testing.assert_array_equal([row["discs"]["ticks"] for row in prefix], np.zeros(120))
    if stream is None:
        return
    # There is no prediction for the first frame. Recover the integer sums before comparing.
    n = np.arange(1000, 1000 * len(stream) + 1, 1000) - 1
    observed = np.array([row["court"]["pred_copy"] for row in prefix[:len(stream)]])
    expected = np.rint(np.asarray(stream)[:, 0] * np.diff(n, prepend=0)).cumsum()
    np.testing.assert_array_equal(np.rint(observed * n), expected, err_msg=str(run))


def training(roots, archive):
    env = json.loads((Path(__file__).parent / "configs/W1_breakout.json").read_text())["env"]
    if env["kind"] != "breakout" or not env["auto_lag"] or "renew" in env:
        raise ValueError("Expected the scripted court without disc renewal")
    for seed in (1, 2):
        seen, stream, single = set(), None, None
        # Rebuild Eight independently even when the experiment has only 120k runs.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            initial = L.Model(settings("Eight")[3]).state_dict()
        for arm, root in roots.items():
            source, module, _, cfg = settings(arm)
            run = root / f"{source}_s{seed}"
            if source == "Single":
                single = run = single_source(run, archive, seed)
            if run in seen:
                continue
            seen.add(run)
            info = json.loads((run / "info.json").read_text())
            np.testing.assert_equal(info["seed"], seed)
            saves = C.STEPS[:12] if module == "camera_wm" else F.LONG_RUNS.get(source, F.STEPS)
            actual = info["config"].copy()
            if source == "Single":
                np.testing.assert_equal(info["schedule"], "sequence")
                # Only the first 120k ticks in this 240k life enter the comparison.
                actual["env"] = actual.pop("court")
            else:
                inputs = C.inputs(run, saves[-1])
                if stream is not None:
                    n = min(len(inputs), len(stream))
                    np.testing.assert_array_equal(inputs[:n], stream[:n], err_msg=str(run))
                if stream is None or len(inputs) > len(stream):
                    stream = inputs
            config = dict(env=env, model=cfg, online=dict(steps=saves[-1], batch=8, watch=1))
            np.testing.assert_equal(actual, config, err_msg=str(run))
            np.testing.assert_equal(run.with_suffix(".status").read_text().strip(), "0", err_msg=str(run))
            expected = {f"ckpt_{t:08d}.pt" for t in (0, *saves)} | {"ckpt_final.pt"}
            if {p.name for p in run.glob("ckpt_*.pt") if p.stat().st_size} != expected:
                raise ValueError(f"Invalid checkpoint sequence in {run}")
            params = F.initial(run, seed, module, cfg, initial)
            np.testing.assert_equal(info["params"], params, err_msg=str(run))
            C.same_weights(run / "ckpt_final.pt", run / f"ckpt_{saves[-1]:08d}.pt")
        if single is not None:
            check_prefix(single, stream)
        print(f"Seed {seed} verified {len(seen)} runs, inputs, initial weights and saves")
    return env


def fixed_inputs(exam, ticks=TICKS):
    """Rebuild availability and straight lines directly from the recorded court states."""
    e, s = exam.regular()
    index = (e[:, None], s[:, None] + np.array([-1, 0, *ticks]))
    ball = exam.state["ball"][index]
    paddle = exam.state["paddle"][index]
    pos = np.stack([ball, np.stack([paddle, np.zeros_like(paddle)], axis=-1)])
    # The top left can still be live when the ball partly crosses the edge.
    corner = np.rint(ball)
    whole = ((corner >= 0) & (corner + exam.cfg.ball <= exam.S)).all(axis=-1)
    visible = np.stack([whole & exam.state["live"][index], np.ones_like(whole)])
    truth, available = pos[:, :, 2:], visible[:, :, 2:]
    previous, last = np.rint(pos[:, :, 0]), np.rint(pos[:, :, 1])
    forecast = last[:, :, None] + (last - previous)[:, :, None] * np.array(ticks)[:, None]
    error = forecast - truth
    readable = available & visible[:, :, :2].all(axis=2, keepdims=True)
    line = np.where(readable, np.hypot(error[..., 0], error[..., 1]), np.nan)
    return dict(e=e, s=s, ticks=ticks, kinds=["ball", "paddle"],
                available=available, truth=truth, line_dist=line)


def measure(a, meta, copy_rmse):
    """Use the project position rule, counting failed detections only for available targets."""
    kinds, active = a["kinds"], a["available"]
    np.testing.assert_array_equal(kinds, ["ball", "paddle"])
    for prefix in ("", "zero_"):
        dist, found = a[prefix + "dist"], a[prefix + "found"]
        np.testing.assert_array_equal(np.isnan(dist), ~active)
        if found.dtype != bool or found.shape != active.shape or (found & ~active).any():
            raise ValueError(f"Invalid {prefix}found flags")
        if np.any(dist < 0) or np.isinf(dist).any():
            raise ValueError(f"Invalid {prefix}distance")
    scores = W.hold_summary(a["dist"], a["found"], kinds)
    for kind in kinds:
        np.testing.assert_array_equal(scores[kind]["held"], meta["held"][kind])
    still = W.hold_summary(a["zero_dist"], a["zero_found"], kinds)
    line = W.hold_summary(a["line_dist"], None, kinds)
    row = dict(ball=scores["ball"]["held"], paddle=scores["paddle"]["held"],
               lost=scores["ball"]["lost"], second_lost=scores["paddle"]["lost"],
               n=active[0].sum(0), line_n=np.isfinite(a["line_dist"][0]).sum(0),
               still=still["ball"]["held"], still_paddle=still["paddle"]["held"],
               line=line["ball"]["held"], line_paddle=line["paddle"]["held"])
    for key, field in (("rmse", "sq"), ("still_rmse", "zero_sq")):
        err = a[field]
        np.testing.assert_equal(err.shape, active.shape[1:])
        if not np.isfinite(err).all() or (err < 0).any():
            raise ValueError(f"Invalid {field}")
        row[key] = [W.rmse(x, len(x) * 64**2) for x in err.T]
    np.testing.assert_allclose(a["rmse"] ** 2 * 64**2, a["sq"], rtol=1e-12)
    np.testing.assert_allclose(meta["next"]["copy_rmse"], copy_rmse, atol=1e-12, rtol=0)
    row["skill"] = 1 - (meta["next"]["rmse"] / copy_rmse) ** 2
    np.testing.assert_allclose(meta["next"]["skill"], row["skill"], atol=1e-12, rtol=0)
    for key in ("unique", "spread"):
        row[key] = a[key].item()
        np.testing.assert_equal(row[key], meta["activity"][key])
    return row


def record(path, expected, fixed):
    meta = json.loads(path.with_suffix(".json").read_text())
    payload = path.with_suffix(".npz").read_bytes()
    expected = dict(expected, sha256=hashlib.sha256(payload).hexdigest())
    np.testing.assert_equal({k: meta[k] for k in expected}, expected, err_msg=str(path))
    with np.load(io.BytesIO(payload)) as file:
        a = dict(file)
    for key, value in fixed.items():
        np.testing.assert_array_equal(a[key], value, err_msg=f"{path} {key}")
    return a, meta


def read(path, expected, fixed, copy_rmse):
    a, meta = record(path, expected, fixed)
    return measure(a, meta, copy_rmse)


def recount(roots, env, steps, summary):
    for arm in roots:
        source = settings(arm)[0]
        saved = C.STEPS[:12] if source == "Single" else F.LONG_RUNS.get(source, F.STEPS)
        if set(steps).difference(saved):
            raise ValueError(f"Requested checkpoints outside {arm}'s court life")
    np.testing.assert_array_equal(summary["ticks"], TICKS)
    np.testing.assert_array_equal(summary["steps"], steps)
    shape = (len(C.EXAMS), 2, len(steps))
    hits = {arm: np.empty((*shape, 2), dtype=int) for arm in roots}
    totals = np.empty((len(C.EXAMS), 2), dtype=int)
    for i, (name, seed) in enumerate(C.EXAMS.items()):
        exam = W.Exam(env, seed=seed)
        mark = hashlib.sha256(exam.frames).hexdigest()[:16]
        fixed = fixed_inputs(exam)
        e, s = fixed["e"], fixed["s"]
        totals[i] = fixed["available"][0].sum(0)[:2]
        copy_rmse = W.rmse(W.sq(exam.frames[e, s], exam.frames[e, s + 1]), len(e) * 64**2)
        for arm, root in roots.items():
            source, module, passes, cfg = settings(arm)
            for j in range(2):
                label = f"{arm}_s{j+1}"
                meta = dict(domain="court", life=label, run=f"{source}_s{j+1}", module=module,
                            passes=passes, model=cfg, training_seed=j+1, exam=name, seed=seed,
                            frames=mark, starts=256, ticks=list(TICKS))
                for k, step in enumerate(steps):
                    path = root / "exams" / name / f"{label}_{step}"
                    row = read(path, dict(meta, step=step), fixed, copy_rmse)
                    for field, value in row.items():
                        saved = summary[f"{arm}_{field}"]
                        np.testing.assert_equal(saved.shape, shape + np.shape(value))
                        np.testing.assert_allclose(saved[i, j, k], value, rtol=0, atol=1e-12,
                                                   err_msg=f"{path} {field}")
                    hits[arm][i, j, k] = np.rint(totals[i] * row["ball"][:2])
        print(f"{name} ({mark}) verified {len(roots) * 2 * len(steps)} records")
    return hits, totals


def verdict(gaps, n):
    """Use exact integer differences and each exam's own number of available balls."""
    delta = gaps.sum(2) * 100
    for sign, value in ((1, "ahead"), (-1, "behind")):
        if ((sign * delta >= 3 * gaps.shape[2] * n).all(1)).sum() >= 3:
            return value
    return "unresolved"


def compare(hits, totals, pairs, decisions):
    labels = set()
    for pair in pairs:
        left, right = pair.split(":")
        for j, tick in enumerate(TICKS[:2]):
            label = f"{left} minus {right} ball +{tick}"
            labels.add(label)
            gaps = (hits[left] - hits[right])[:, :, -6:, j]
            n = totals[:, j, None]
            saved = decisions[label]
            delta = gaps.mean(2) / n
            np.testing.assert_allclose(saved["delta"], delta, rtol=0, atol=1e-12, err_msg=label)
            np.testing.assert_allclose(saved["mean"], delta.mean(0), rtol=0, atol=1e-12, err_msg=label)
            np.testing.assert_equal(saved["verdict"], verdict(gaps, n), err_msg=label)
            drops = [verdict(np.delete(gaps, k, axis=2), n) for k in range(6)]
            np.testing.assert_equal(saved["omissions"], drops, err_msg=label)
            print(label, saved["verdict"], f"{drops.count(saved['verdict'])}/6")
    np.testing.assert_equal(sorted(decisions), sorted(labels))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--compare", nargs="+", required=True)
    p.add_argument("--steps", nargs="+", type=int, default=F.STEPS)
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    if len(args.steps) < 6 or sorted(set(args.steps)) != list(args.steps):
        p.error("Expected at least six ordered, distinct checkpoints")
    roots = F.roots_for(args.out, args.arms)
    env = training(roots, args.archive)
    with np.load(args.out / "court.npz") as file:
        hits, totals = recount(roots, env, args.steps, dict(file))
    compare(hits, totals, args.compare, json.loads((args.out / "decisions.json").read_text()))
