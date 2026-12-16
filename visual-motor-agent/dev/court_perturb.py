"""Task 00191. Test the same latent-input perturbations as on discs, on the court."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from clip_eval import EXAMS, exam_for, fingerprint
from court_eval import ENV, MARKS, KINDS
import regular_probe as R
import wm_measures as W


def measure(out, baseline):
    models, env = R.models(out, baseline)
    if env != ENV:
        raise ValueError("Use the scripted court models")
    shape = (len(R.ARMS), 2, len(EXAMS), len(R.CONDITIONS))
    d = np.empty((*shape, 2, 256, len(R.TICKS)))
    found = np.empty_like(d, dtype=bool)
    sq = np.empty((*shape, 256, len(R.TICKS)))
    hashes = []
    for i, name in enumerate(EXAMS):
        exam = exam_for(env, name)
        np.testing.assert_equal(fingerprint(exam), MARKS[name])
        e, s = exam.regular()
        real = exam.frames[e[:, None], s[:, None] + np.array(R.TICKS)]
        draws = R.fixed_draws(exam.seed, len(e))
        hashes.append([hashlib.sha256(draws[k].numpy()).hexdigest() for k in R.CONDITIONS[1:]])
        for a, arm in enumerate(R.ARMS):
            for j, seed in enumerate(R.SEEDS):
                predictions = R.forecasts(models[arm, seed], exam, draws)
                for c, frames in enumerate(predictions):
                    ix = a, j, i, c
                    sq[ix] = W.sq(frames, real)
                    for h, tick in enumerate(R.TICKS):
                        dist, flags, kinds = W.read_things(exam, e, s + tick - 1, frames[:, h:h+1])
                        assert tuple(kinds) == KINDS
                        d[ix][..., h] = dist[..., 0]
                        found[ix][..., h] = flags[..., 0]
    return dict(arms=R.ARMS, seeds=R.SEEDS, conditions=R.CONDITIONS, ticks=R.TICKS,
                e=e, s=s, kinds=KINDS, exams=tuple(EXAMS.values()), frames=list(MARKS.values()),
                draw_sha256=np.asarray(hashes), step=R.STEP, dist=d, found=found, sq=sq)


def summarize(raw):
    # Pool eligible starts across all four recordings for each seed and input.
    dist, found = raw["dist"], raw["found"]
    visible = np.isfinite(dist)
    hits = (found & (dist <= W.HOLD)).sum((2, 5))
    n = visible.sum((2, 5))
    if not n.all():
        raise ValueError("No readable examples for a court target")
    scores = dict(n=n[..., 0, :])
    for name, value in (("ball", hits[..., 0, :]/n[..., 0, :]),
                        ("paddle", hits[..., 1, :]/n[..., 1, :]),
                        ("rmse", np.sqrt(raw["sq"].mean((2, 4))/64**2))):
        change = value - value[:, :, :1]
        scores.update({name: value, name+"_change": change, name+"_vs_eight": change - change[:1]})
    return scores


def check(raw, scores, out, baseline):
    for i, name in enumerate(EXAMS):
        draws = R.fixed_draws(EXAMS[name], 256)
        for m, mode in enumerate(R.CONDITIONS[1:]):
            assert hashlib.sha256(draws[mode].numpy()).hexdigest() == raw["draw_sha256"][i, m]
    for a, arm in enumerate(R.ARMS):
        root = baseline if arm == "Eight" else out
        for j, seed in enumerate(R.SEEDS):
            for i, name in enumerate(EXAMS):
                p = root / "exams" / name / f"{arm}_s{seed}_{R.STEP}.npz"
                with np.load(p) as ref:
                    for key in ("e", "s", "kinds"):
                        np.testing.assert_array_equal(raw[key], ref[key])
                    for key in ("dist", "found", "sq"):
                        np.testing.assert_allclose(raw[key][a, j, i, 0], ref[key][..., :2],
                                                   rtol=1e-6, atol=1e-6, err_msg=str(p))
                    expected = np.broadcast_to(ref["available"][..., :2], raw["dist"][a, j, i].shape)
                    np.testing.assert_array_equal(np.isfinite(raw["dist"][a, j, i]), expected)
            for c in range(3):
                # Combine exam and start axes for the standard project reader.
                d, f = [raw[k][a, j, :, c].transpose(1, 0, 2, 3).reshape(2, -1, 2)
                        for k in ("dist", "found")]
                read = W.hold_summary(d, f, KINDS)
                for kind in KINDS:
                    np.testing.assert_array_equal(scores[kind][a, j, c], read[kind]["held"])
                err = np.linalg.norm(raw["sq"][a, j, :, c].reshape(-1, 2)**.5, axis=0) / (32 * 64)
                np.testing.assert_allclose(scores["rmse"][a, j, c], err, rtol=1e-7)


def report(scores):
    rows = ["## Court input tests at 60k", "",
            "Each row pools four exams. Changes are relative to the clean input for the same model. "
            "The last column for each measure subtracts the corresponding change for Eight. "
            "Position changes are in percentage points. Pixel error is RMSE in grey levels.", "",
            "| Model | Seed | Input | Tick | Balls | Ball | Change | vs Eight | Paddle | Change | vs Eight | RMSE | Change | vs Eight |",
            "|" + "---|" * 14]
    for a, arm in enumerate(R.ARMS):
        for j, seed in enumerate(R.SEEDS):
            for c, mode in enumerate(R.CONDITIONS):
                for h, tick in enumerate(R.TICKS):
                    ix = a, j, c, h
                    cells = [arm, str(seed), mode, f"+{tick}", str(scores["n"][ix])]
                    for key in KINDS:
                        cells += [f"{scores[key][ix]:.2%}", f"{100*scores[key+'_change'][ix]:+.2f}",
                                  f"{100*scores[key+'_vs_eight'][ix]:+.2f}"]
                    cells += [f"{scores['rmse'][ix]:.3f}", f"{scores['rmse_change'][ix]:+.3f}",
                              f"{scores['rmse_vs_eight'][ix]:+.3f}"]
                    rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    args = p.parse_args()
    records = measure(args.out, args.baseline)
    scores = summarize(records)
    check(records, scores, args.out, args.baseline)
    np.savez_compressed(args.out / "probe.npz", **records, **scores)
    (args.out / "probe.md").write_text(report(scores))
    print("Verified all clean records and all paired court input readings")
