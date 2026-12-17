"""Task 00194. Recount archived court forecasts by motion using the four open exams.

    ./venv/bin/python -B rollout_course.py --out ~/data/research/visual-motor-agent/exp_00180

A source outside OUT/court can be given as --arms Eight=/path/to/run/root Mask.
No weights are loaded. Classification uses the true trajectory for analysis only.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from clip_eval import EXAMS, exam_for, fingerprint
from court_eval import ENV, MARKS, TICKS
from forecast_tables import parse_roots
import wm_measures as W

GROUPS = ("Straight", "Changed", "Pause")


def paths(exam, ticks=TICKS):
    """Classify each start at each offset using the step from s-1 to s as the reference."""
    if exam.kind != "breakout" or exam.seed not in EXAMS.values():
        raise ValueError("Use one of the four open court recordings")
    e, s = exam.regular()
    horizon = max(ticks)
    if s.min() < 1 or s.max() + horizon >= exam.T:
        raise ValueError("Incomplete trajectory")
    _, course, _, kinds = W.on_course(exam, e, s, horizon)
    if kinds[0] != "ball":
        raise ValueError("Expected the ball first")
    straight = course[0][:, np.asarray(ticks)-1]
    live = exam.state["live"][e[:, None], s[:, None] + np.arange(-1, horizon+1)]
    pause = ~np.logical_and.accumulate(live, axis=1)[:, np.asarray(ticks)+1]
    whole = np.stack([exam.things(e, s + h)[0]["ok"] for h in ticks], axis=1)
    masks = np.stack([straight, ~straight & ~pause, pause]) & whole
    np.testing.assert_array_equal(masks.sum(0), whole.astype(int))
    return masks


def count(record, masks):
    """Return hit and missed detection counts by group and offset."""
    d, f = record["dist"][0], record["found"][0]
    eligible = masks.any(0)
    np.testing.assert_array_equal(np.isfinite(d), eligible)
    np.testing.assert_array_equal(record["available"][0], eligible)
    if np.any(f & ~eligible):
        raise ValueError("Found a ball in an unavailable target")
    return (masks & f & (d <= W.HOLD)).sum(1), (masks & ~f).sum(1)


def collect(court, roots):
    with np.load(court / "court.npz") as f:
        summary = dict(f)
    np.testing.assert_array_equal(summary["ticks"], TICKS)
    steps = summary["steps"][-6:]
    if len(steps) != 6 or not (np.diff(steps) > 0).all():
        raise ValueError("Need six consecutive comparison saves")
    # Axes in hits and misses are recording, model, seed, save, group, horizon.
    shape = (len(EXAMS), len(roots), 2, len(steps), len(GROUPS), len(TICKS))
    hits = np.empty(shape, int)
    missed = np.empty_like(hits)
    flags = []
    for i, name in enumerate(EXAMS):
        exam = exam_for(ENV, name)
        mark = fingerprint(exam)
        if mark != MARKS[name]:
            raise ValueError(f"Recording differs at {name}")
        masks = paths(exam)
        flags.append(masks)
        e, s = exam.regular()
        for a, (arm, root) in enumerate(roots.items()):
            for j, seed in enumerate((1, 2)):
                life = f"{arm}_s{seed}"
                for k, step in enumerate(steps):
                    path = root / "exams" / name / f"{life}_{step}"
                    blob = path.with_suffix(".npz").read_bytes()
                    meta = json.loads(path.with_suffix(".json").read_text())
                    expected = dict(domain="court", exam=name, seed=exam.seed, starts=len(e), frames=mark,
                                    step=step, life=life, training_seed=seed, sha256=hashlib.sha256(blob).hexdigest())
                    if any(meta[key] != value for key, value in expected.items()):
                        raise ValueError(f"Unexpected record at {path}")
                    idx = i, a, j, k
                    with np.load(io.BytesIO(blob)) as raw:
                        for key, value in dict(e=e, s=s, ticks=TICKS, kinds=["ball", "paddle"]).items():
                            np.testing.assert_array_equal(raw[key], value, err_msg=str(path))
                        hits[idx], missed[idx] = count(raw, masks)
            n = masks.sum((0, 1))
            np.testing.assert_array_equal(summary[arm+"_n"][i, :, -6:], np.broadcast_to(n, (2, 6, len(n))))
            for key, values in (("ball", hits), ("lost", missed)):
                np.testing.assert_array_equal(values[i, a].sum(2)/n, summary[f"{arm}_{key}"][i, :, -6:])
    return dict(hits=hits, missed=missed, masks=np.stack(flags), steps=steps, ticks=TICKS, groups=GROUPS,
                arms=list(roots), exams=tuple(EXAMS.values()), seeds=(1, 2), e=e, s=s)


def table(data):
    n = data["masks"].sum(2)
    # Each recording has equal weight. Never turn an empty group into a zero score.
    totals = n[:, None, None, None]
    scores = np.divide(data["hits"], totals, where=totals > 0, out=np.full(data["hits"].shape, np.nan))
    accuracy = scores.mean((0, 2, 3))
    lines = ["### Ball position by trajectory (%)", "",
             "| Path | Offset | Targets | " + " | ".join(data["arms"]) + " |",
             "|" + "---|"*(3 + len(data["arms"]))]
    for h, tick in enumerate(data["ticks"]):
        for g, group in enumerate(data["groups"]):
            values = [f"{100*v:.2f}" if np.isfinite(v) else "—" for v in accuracy[:, g, h]]
            fields = [group, f"+{tick}", str(n[:, g, h].sum()), *values]
            lines.append("| " + " | ".join(fields) + " |")
    lines += ["", "Counts pool distinct eligible targets across the four exams. Percentages weight exams, seeds "
              "and the final six saves equally. A dash means at least one exam had no targets in that group.",
              "", "Straight keeps the velocity of the last observed step through the target. Changed includes other "
              "uninterrupted flights. Pause includes at least one inactive frame from the penultimate observation "
              "through the target. Only whole active balls at the target are scored.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=("Eight", "Mask"))
    args = p.parse_args()
    root = args.out / "court"
    raw = collect(root, parse_roots(root, args.arms))
    dest = args.out / "paths"
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "court.npz", **raw)
    (dest / "tables.md").write_text(table(raw))
    print(table(raw))
