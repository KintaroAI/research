"""Task 00199. Summarize and recount the two-by-two memory intervention."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path

import numpy as np
import torch

from forecast_report import section
from court_check import verdict
import memory_roll as M
import readme_images as R
import wm_video as V

GAPS = M.P.GAPS
STEPS = M.P.STEPS
PAIRS = (("Roll", "ResetRoll"), ("Roll", "Missing"), ("Missing", "ResetMissing"),
         ("ResetRoll", "ResetMissing"))


def summarize(a, arm, check=False):
    dist, found, sq, grey = (a[arm+"_"+field] for field in ("dist", "found", "sq", "mean"))
    kinds = a["kinds"]
    first, other = kinds[0], kinds[-1]
    if check:
        counts = M.W.hold_summary(dist, found, kinds)
        return dict(n=np.isfinite(dist[kinds == first]).sum((0, 1)), accuracy=counts[first]["held"], lost=counts[first]["lost"], other=counts[other]["held"],
                    rmse=[M.W.rmse(x, 4096*len(x)) for x in sq.T], grey=grey.sum(0)/len(grey))
    hits = found & (dist <= M.W.HOLD)
    def rate(mask, kind):
        valid = np.isfinite(dist) & (kinds[:, None, None] == kind)
        return (mask & valid).sum((0, 1))/valid.sum((0, 1))
    return dict(n=np.isfinite(dist[kinds == first]).sum((0, 1)), accuracy=rate(hits, first), lost=rate(~found, first), other=rate(hits, other),
                rmse=np.sqrt(sq.mean(0)/4096), grey=grey.mean(0))


def collect(out, data, world, check=False):
    root = data/M.SOURCES[world]
    arrays = {}
    for j, seed in enumerate((1, 2)):
        for k, step in enumerate(STEPS):
            if check:
                _, _, digest = M.load(root, seed, step)
            for i, (original, path, meta) in enumerate(M.records(root, out, world, seed, step)):
                if check:
                    meta["weights"] = digest
                if not M.complete(path, meta):
                    raise ValueError(f"Missing or damaged readings at {path}")
                with np.load(path.with_suffix(".npz")) as f:
                    a = dict(f)
                if check:
                    with np.load(original.with_suffix(".npz")) as f:
                        M.validate(a, f)
                for arm in M.ARMS:
                    for key, value in summarize(a, arm, check).items():
                        matrix = arrays.setdefault(arm+"_"+key, np.empty((4, 2, len(STEPS), len(GAPS))))
                        matrix[i, j, k] = value
    return arrays


def decisions(values):
    results = {}
    for left, right in PAIRS:
        for i, g in enumerate(GAPS):
            n = values["Roll_n"][:, 0, 0, i, None].astype(int)
            counts = []
            for arm in (left, right):
                actual = values[arm+"_n"][..., i]
                np.testing.assert_array_equal(actual, np.broadcast_to(n[..., None], actual.shape))
                h = values[arm+"_accuracy"][..., i]*actual
                np.testing.assert_allclose(h, np.rint(h), rtol=0, atol=1e-10)
                counts.append(np.rint(h).astype(int))
            gaps = counts[0]-counts[1]
            delta = gaps.mean(2)/n
            results[f"{left} vs {right}, +{g+8}"] = dict(
                delta=delta.tolist(), mean=delta.mean(0).tolist(), verdict=verdict(gaps, n),
                omissions=[verdict(np.delete(gaps, k, 2), n) for k in range(len(STEPS))])
    return results


def recount(values, decisions):
    def rule(delta):
        for sign, label in ((1, "ahead"), (-1, "behind")):
            # Recount to twelve places. The smallest nonzero margin is larger than 1e-6.
            if sum(all(round(x*sign, 12) >= .03 for x in row) for row in delta) >= 3:
                return label
        return "unresolved"
    for left, right in PAIRS:
        for i, g in enumerate(GAPS):
            record = decisions[f"{left} vs {right}, +{g+8}"]
            diff = values[left+"_accuracy"][..., i]-values[right+"_accuracy"][..., i]
            np.testing.assert_allclose(record["delta"], diff.mean(2), atol=1e-14)
            np.testing.assert_allclose(record["mean"], diff.mean((0, 2)), atol=1e-14)
            expected = [rule(diff.mean(2))]+[rule(np.delete(diff, k, 2).mean(2)) for k in range(len(STEPS))]
            np.testing.assert_equal([record["verdict"], *record["omissions"]], expected)


def tables(world, values, results):
    heads = [f"+{g+8}" for g in GAPS]
    second = "poison" if world == "discs" else "paddle"
    for field, label in (("accuracy", "Position (%)"), ("lost", "Missed (%)"), ("other", second+" (%)"),
                         ("rmse", "Pixel RMSE"), ("grey", "Mean intensity")):
        factor = 100 if field in ("accuracy", "lost", "other") else 1
        section(label, ["Condition", *heads],
                [[a, *(f"{x*factor:.2f}" for x in values[a+"_"+field].mean((0, 1, 2)))] for a in M.ARMS])
    section("Paired differences in percentage points", ["Contrast", "Seed 1", "Seed 2", "Decision", "Stable"],
            [[key, *(f"{100*x:+.2f}" for x in d["mean"]), d["verdict"],
              f"{d['omissions'].count(d['verdict'])}/6"] for key, d in results.items()])
    section("Position at +40 (%)", ["Condition", "Seed", *(f"{s//1000}k" for s in STEPS)],
            [[a, j+1, *(f"{x*100:.2f}" for x in values[a+"_accuracy"][:, j, :, 3].mean(0))]
             for a in M.ARMS for j in range(2)])


def figure(out):
    fig, axes = R.plt.subplots(1, 2, figsize=(9.6, 4.8), dpi=100)
    fig.subplots_adjust(top=.73, bottom=.22, left=.08, right=.98, wspace=.2)
    fig.text(.035, .90, "What does the recurrent state add during a gap?", fontsize=17, weight="bold", color=R.INK)
    fig.text(.035, .83, "Within two pixels, eight ticks after the gap    /    Two seeds, four recordings, six checkpoints",
             fontsize=10, color=R.MUTED_INK)
    labels = ("Predict", "Predict after reset", "Missing input", "Missing after reset")
    for axis, (world, title) in zip(axes, (("discs", "Food discs"), ("court", "Active ball"))):
        with np.load(out/world/"summary.npz") as d:
            for i, arm in enumerate(M.ARMS):
                y = 100*d[arm+"_accuracy"].mean((0, 1, 2))
                axis.plot(range(len(GAPS)), y, "--" if i%2 else "-", marker="o" if i%2 else "s",
                          color=("#2164a7", "#bd561a")[i//2], label=labels[i], lw=2, ms=5,
                          markerfacecolor="white" if i%2 else None)
        axis.set_title(title, fontsize=12)
        axis.set_xticks(range(len(GAPS)), GAPS)
        axis.set_xlabel("Missing frames")
        axis.set_ylim(-3, 100)
        axis.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Position accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="lower center", frameon=False, fontsize=10)
    R.save(fig, str(out/"images"/"memory.png"))


@torch.inference_mode()
def scenes(out, data):
    # Show the same real histories as the memory studies. Render both seeds.
    import memory_media as discs
    import court_memory_media as court
    for world, select in (("discs", discs.pair), ("court", court.pair)):
        root = data/M.SOURCES[world]
        for seed in (1, 2):
            model, env, _ = M.load(root, seed, STEPS[-1])
            exam = M.exam_for(env, "spare3001")
            idx, observed = select(exam)
            e, s = (a[idx] for a in exam.regular())
            ctx = model.context(observed)
            cleared = (torch.zeros_like(ctx[0]), *ctx[1:])
            forecasts = [model.roll(c, 72)[:2].numpy() for c in (ctx, cleared)]
            path = out/world/"spare3001"/f"Carry_s{seed}_{STEPS[-1]}.npz"
            with np.load(path) as a:
                for arm, frames in zip(M.ARMS[:2], forecasts):
                    for i, gap in enumerate(GAPS):
                        err = M.W.sq(frames[:, gap+7], exam.frames[e, s+gap+8])
                        np.testing.assert_array_equal(err, a[arm+"_sq"][idx, i])
            yield from V.frames(exam, e, s, list(zip(("Keep state", "Reset once"), forecasts)),
                                real=24, scale=4, hold=8, title=f"{world.title()}   /   Exam 3001   /   Seed {seed}   /   120k ticks")


def main(action, out, data):
    if action == "media":
        figure(out)
        print(V.write_mp4(str(out/"videos"/"memory.mp4"), scenes(out, data), fps=12), "frames")
        return
    for world in M.SOURCES:
        check = action == "check"
        values = collect(out, data, world, check)
        summary, path = out/world/"summary.npz", out/world/"decisions.json"
        if check:
            with np.load(summary) as d:
                for k, v in values.items():
                    np.testing.assert_allclose(d[k], v, atol=1e-14)
            recount(values, json.loads(path.read_text()))
            print(world, "verified", len(values), "arrays and", len(PAIRS)*len(GAPS), "comparisons")
        else:
            results = decisions(values)
            np.savez_compressed(summary, **values)
            path.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
            with (out/world/"tables.md").open("w") as f, redirect_stdout(f):
                tables(world, values, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("tables", "check", "media"))
    p.add_argument("--data", type=Path, default=M.DATA)
    p.add_argument("--out", type=Path, required=True)
    main(**vars(p.parse_args()))
