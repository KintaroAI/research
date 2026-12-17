"""Task 00203. Score the three-way distribution at +8 and sample independent paths.

    ./venv/bin/python -B futures_eval.py --out /path/to/exp_00189
    ./venv/bin/python -B futures_eval.py --out /path/to/exp_00189 --check

The checker starts from the saved candidate images and logits. It does not run a model.
"""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from clip_eval import EXAMS, STEPS, exam_for, fingerprint
from clip_tables import table
from court_eval import ENV, MARKS
from forecast_eval import save
import futures_wm as M
import wm_measures as W
import wm_video as V


ARMS = ("Average", "Winner")
SEEDS = (1, 2)
TARGET = {"discs": "food", "court": "ball"}
DISC_ENV = json.loads(Path(__file__).with_name("configs").joinpath("W1_discs.json").read_text())["env"]
ENVIRONMENTS = {"discs": dict(DISC_ENV, renew=500), "court": ENV}
FRAMES = {"court": MARKS, "discs": dict(work="5968c92325bec70e", spare3001="bfeb90c9bb39eed8",
                                         spare3002="f505930f20191db6", spare3003="1d23755f9c04b389")}
K = M.K


def recording(world, name):
    exam = exam_for(ENVIRONMENTS[world], name)
    if fingerprint(exam) != FRAMES[world][name] or len(exam.regular()[0]) != 256:
        raise ValueError(f"Unexpected recording for {world} {name}")
    return exam


def observed(exam, e, s):
    return torch.from_numpy(exam.frames[e[:, None], s[:, None] + np.arange(-23, 1)])


@torch.inference_mode()
def candidates(model, frames):
    """Decode the last image of all candidates. The evaluator supplies no targets."""
    images, logits = [], []
    for x in frames.split(64):
        grids, scores = model.candidates(model.history(x))
        last = model.paint(grids[:, :, -1:].flatten(0, 1))[:, -1]
        images.append((last * 255).round().clamp(0, 255).byte().unflatten(0, (len(x), K)))
        logits.append(scores)
    return torch.cat(images).numpy(), torch.cat(logits).numpy()


def image_scores(images, logits, truth, check=False):
    """Average all starts, including pauses, with replacement for the two-draw expectation."""
    if (images.shape != (len(truth), K, 64, 64) or images.dtype != np.uint8
            or logits.shape != images.shape[:2] or not np.isfinite(logits).all()):
        raise ValueError("Expected three 64 × 64 grey images and three finite logits per start")
    if check:
        # Form the complete distance matrix with an independent implementation.
        p = torch.from_numpy(logits).double().softmax(1).numpy()
        v = images.astype(np.float64).reshape(len(images), K, -1)
        d = np.linalg.norm(v - truth.reshape(len(images), 1, -1), axis=-1) / 64
        pair = np.linalg.norm(v[:, :, None] - v[:, None], axis=-1) / 64
        spread = np.einsum("bi,bij,bj->b", p, pair, p)
        collapsed = (pair.max((1, 2)) == 0).mean()
    else:
        x = logits.astype(np.float64)
        p = np.exp(x - x.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        d = np.sqrt(W.sq(images, truth[:, None])) / 64
        i, j = np.triu_indices(K, k=1)
        pair = np.sqrt(W.sq(images[:, i], images[:, j])) / 64
        spread = 2 * (p[:, i] * p[:, j] * pair).sum(1)
        collapsed = (pair.max(1) == 0).mean()
    expected = (d * p).sum(1)
    return dict(energy=(expected - .5 * spread).mean(), expected=expected.mean(),
                diversity=spread.mean(), confidence=p.max(1).mean(), collapsed=collapsed,
                white=(images == 255).mean())


def positions(exam, kind, e, s, images, logits, check=False):
    """Any candidate may cover a target. Two discs can be covered by different candidates."""
    top = logits.argmax(1)
    if check:
        # Locate each target independently and count hits at its known visibility.
        eligible = chosen = covered = 0
        for thing in exam.things(e, s + 8):
            if thing["kind"] != kind:
                continue
            valid = thing["ok"]
            hits = []
            for branch in range(K):
                shift, gain = W.locate(images[:, branch], thing)
                hits.append(valid & (gain > 0) & (np.hypot(*shift.T) <= W.HOLD))
            eligible += int(valid.sum())
            chosen += int(np.stack(hits)[top, np.arange(len(top))].sum())
            covered += int(np.any(hits, axis=0).sum())
        return dict(n=eligible, top=chosen / eligible, coverage=covered / eligible)
    dist, found, kinds = W.read_things(exam, e.repeat(K), (s + 7).repeat(K),
                                       images.reshape(-1, 1, 64, 64))
    d, f = [a.reshape(len(kinds), len(e), K) for a in (dist, found)]
    sel = np.array(kinds) == kind
    hit = (f & (d <= W.HOLD))[sel]
    n = np.isfinite(d[sel, :, 0]).sum()
    return dict(n=n, top=hit[:, np.arange(len(e)), top].sum() / n, coverage=hit.any(2).sum() / n)


def collect(out, check=False):
    """Generate missing records once. The saved rows index exam, training seed and save."""
    data = dict(steps=np.array(STEPS), exams=np.array(list(EXAMS.values())))
    shape = (len(EXAMS), len(SEEDS), len(STEPS))
    for world, kind in TARGET.items():
        exams = {name: recording(world, name) for name in EXAMS}
        for arm in ARMS:
            for j, seed in enumerate(SEEDS):
                life = f"{arm}_s{seed}"
                run = out / world / life
                info = json.loads((run / "info.json").read_text())
                cfg = info["config"]
                if (info["seed"] != seed or cfg["env"] != ENVIRONMENTS[world]
                        or cfg["model"]["objective"] != arm.lower() or cfg["online"]["steps"] != STEPS[-1]):
                    raise ValueError(f"Wrong model, duration, seed or world for {run}")
                for k, step in enumerate(STEPS):
                    path = run / f"ckpt_{step:08d}.pt"
                    with path.open("rb") as f:
                        weights = hashlib.file_digest(f, "sha256").hexdigest()
                    model = None
                    for i, (name, exam) in enumerate(exams.items()):
                        base = out / world / "futures" / name / f"{life}_{step}"
                        e, s = exam.regular()
                        expected = dict(life=life, step=step, checkpoint=weights, world=world, exam=name,
                                        frames=FRAMES[world][name], seed=exam.seed, starts=len(s), tick=8)
                        marker = base.with_suffix(".json")
                        if not check and not marker.exists():
                            if model is None:
                                model = M.load(path, device="cpu")
                                np.testing.assert_equal(model.cfg, cfg["model"])
                            images, logits = candidates(model, observed(exam, e, s))
                            save(base, dict(e=e, s=s, images=images, logits=logits), expected)
                        else:
                            payload = base.with_suffix(".npz").read_bytes()
                            expected["sha256"] = hashlib.sha256(payload).hexdigest()
                            if json.loads(marker.read_text()) != expected:
                                raise ValueError(f"Record does not match checkpoint or exam at {base}")
                            with np.load(io.BytesIO(payload)) as f:
                                np.testing.assert_equal((f["e"], f["s"]), (e, s))
                                images, logits = f["images"], f["logits"]
                        row = image_scores(images, logits, exam.frames[e, s + 8], check)
                        row.update(positions(exam, kind, e, s, images, logits, check))
                        for field, value in row.items():
                            data.setdefault(f"{world}_{arm}_{field}", np.empty(shape))[i, j, k] = value
                print(world, life, len(STEPS) * len(exams), "records", flush=True)
    return data


def comparison(average, winner, check=False):
    """Relative reductions use Average as the fixed denominator in both directions."""
    if average.shape != (4, 2, 6) or winner.shape != average.shape:
        raise ValueError("Need four recordings, two seeds and six matched saves")
    if not (np.isfinite(average).all() and np.isfinite(winner).all() and (average > 0).all() and (winner >= 0).all()):
        raise ValueError("Relative reductions require finite scores and a positive reference")

    def compare(a, w):
        if check:
            x, y = a.sum(2), w.sum(2)
            ahead = sum(all(100 * q <= 97 * p) for p, q in zip(x, y)) >= 3
            behind = sum(all(100 * q >= 103 * p) for p, q in zip(x, y)) >= 3
            delta = 1 - y / x
        else:
            x, y = a.mean(2), w.mean(2)
            delta = (x - y) / x
            ahead = (y <= .97 * x).all(1).sum() >= 3
            behind = (y >= 1.03 * x).all(1).sum() >= 3
        return delta, "ahead" if ahead else "behind" if behind else "unresolved"

    delta, verdict = compare(average, winner)
    omitted = [compare(np.delete(average, i, 2), np.delete(winner, i, 2))[1] for i in range(6)]
    return dict(delta=delta.tolist(), mean=delta.mean(0).tolist(), verdict=verdict, omissions=omitted)


def report(data, pairs):
    print("Image distances use the Euclidean norm divided by 64 on grey levels from 0 to 255. "
          "Every start contributes, including pauses. Energy is expected error minus half the "
          "expected distance between independent draws (diversity). Lower energy is better.\n")
    fields = ("energy", "expected", "diversity", "confidence", "collapsed", "white", "top", "coverage")
    table("Three candidates at +8 over six saves", ["World", "Model", "Seed", *fields],
          [[world, arm, seed, *(data[f"{world}_{arm}_{f}"][:, j].mean() for f in fields)]
           for world in TARGET for arm in ARMS for j, seed in enumerate(SEEDS)])
    print("Confidence is the mean highest probability. Collapsed counts starts with three identical "
          "images and white counts fully white pixels across all candidates, both as fractions. "
          "Top scores the most probable image on food discs or eligible balls within two pixels. "
          "Coverage is an oracle upper bound allowing a different branch per target. "
          "Both are fractions and count missing detections as misses.\n")
    labels = [f"{step//1000}k" for step in STEPS]
    table("Mean energy by checkpoint", ["World", "Model", "Seed", *labels],
          [[world, arm, seed, *data[f"{world}_{arm}_energy"][:, j].mean(0)]
           for world in TARGET for arm in ARMS for j, seed in enumerate(SEEDS)])
    table("Winner energy reduction relative to Average (%)", ["World", "Exam", "Seed 1", "Seed 2"],
          [[world, seed, *(100 * np.array(pair["delta"][i]))]
           for world, pair in pairs.items() for i, seed in enumerate(EXAMS.values())])
    table("Full decision and decision after omitting each save", ["World", "Full", *labels],
          [[world, pair["verdict"], *pair["omissions"]] for world, pair in pairs.items()])


@torch.inference_mode()
def paths(model, frames, seed):
    """Use a local generator. Each draw samples a new branch on its own history every block."""
    gen = torch.Generator().manual_seed(seed)
    top = model.dream(frames, 100)
    draws = model.dream(frames.repeat_interleave(3, 0), 100, gen=gen)
    return torch.cat([top[:, None], draws.unflatten(0, (len(frames), 3))], 1).numpy()


def movie(out):
    """Two fixed starts from the same open recording in each world, with raw forecasts."""
    e, s = np.array([0, 0]), np.array([200, 700])
    labels = ("Top choice", "Sample 1", "Sample 2", "Sample 3")
    for w, world in enumerate(TARGET):
        exam = recording(world, "spare3001")
        frames = observed(exam, e, s)
        for a, arm in enumerate(ARMS):
            rows = []
            for seed in SEEDS:
                run = out / world / f"{arm}_s{seed}"
                model = M.load(run / f"ckpt_{STEPS[-1]:08d}.pt", device="cpu")
                rows.append(paths(model, frames, 203000 + 100*w + 10*a + seed))
            for i, start in enumerate(s):
                title = (f"{world.title()}    /    {arm} at 60k    /    Exam 3001, copy 0, tick {start}"
                         "    /    Training seed 1 above, seed 2 below")
                columns = [(label, np.stack([row[i, j] for row in rows])) for j, label in enumerate(labels)]
                yield from V.frames(exam, [0, 0], [start, start], columns, real=24, scale=3, title=title,
                                    hold=10, rims=False)


def run(out, check=False):
    data = collect(out, check)
    pairs = {world: comparison(data[f"{world}_Average_energy"], data[f"{world}_Winner_energy"], check)
             for world in TARGET}
    summary = out / "futures.npz"
    decisions = out / "futures_decisions.json"
    if check:
        with np.load(summary) as saved:
            np.testing.assert_equal(set(data), set(saved))
            for key, values in data.items():
                np.testing.assert_allclose(values, saved[key], rtol=0, atol=1e-11, err_msg=key)
        actual = json.loads(decisions.read_text())
        np.testing.assert_equal(set(actual), set(pairs))
        for world, entry in pairs.items():
            for field in ("delta", "mean"):
                np.testing.assert_allclose(actual[world][field], entry[field], rtol=0, atol=1e-11)
            for field in ("verdict", "omissions"):
                np.testing.assert_equal(actual[world][field], entry[field])
        print("Verified both energy comparisons, 12 omissions, image scores and coverage.")
        return
    np.savez_compressed(summary, **data)
    decisions.write_text(json.dumps(pairs, allow_nan=False, indent=2) + "\n")
    with (out / "futures.md").open("w") as f, redirect_stdout(f):
        report(data, pairs)
    path = out / "videos" / "futures.mp4"
    print(path, V.write_mp4(str(path), movie(out), fps=12), "frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.out, args.check)
