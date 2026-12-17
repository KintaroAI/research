"""Paired prediction studies on the same recordings and training seeds in both worlds."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path

import numpy as np

import clip_eval as E
import court_check as CC
import court_tables as CT
import forecast_check as FC
import forecast_tables as FT
from forecast_report import section
from forecast_eval import TICKS
import latent_wm as L
import long_clip_check as LC
import wm_measures as W

# Each row is a training module and its full set of nonstandard settings.
MODELS = dict(
    Eight=("latent_wm", {}), Mask=("regular_wm", dict(perturb="mask")),
    Quad=("refine_wm", dict(refine_steps=4)), MaskQuad=("mask_refine", dict(refine_steps=4, perturb="mask")),
    Feed=("consistency_wm", dict(two_blocks=1, consistency=0.)),
    Align=("consistency_wm", dict(two_blocks=1, consistency=.5)),
    Parallel=("dual_rate_wm", dict(block=4, window=28, dual="parallel")),
    Guide=("dual_rate_wm", dict(block=4, window=28, dual="guide")),
    RecentOnly=("history_wm", dict(window=72, history="recent")),
    Pooled=("history_wm", dict(window=72, history="pooled")),
    Average=("futures_wm", dict(objective="average")), Winner=("futures_wm", dict(objective="winner")))
ARMS = {180: ("Eight", "Mask"), 181: ("Quad", "MaskQuad", "QuadFirst", "MaskQuadFirst"),
        183: ("Feed", "Align"), 184: ("Parallel", "Guide"), 188: ("RecentOnly", "Pooled"),
        189: ("Average", "Winner")}
CONTRASTS = {180: ["Mask:Eight"],
             181: ["MaskQuad:Mask", "MaskQuad:Quad", "Quad:Eight", "Quad:QuadFirst",
                   "MaskQuad:MaskQuadFirst", "QuadFirst:Eight", "MaskQuadFirst:Mask", "Mask:Eight"],
             183: ["Align:Feed"], 184: ["Guide:Parallel", "Guide:Eight", "Parallel:Eight"],
             188: ["Pooled:RecentOnly", "Pooled:Eight", "RecentOnly:Eight"], 189: ["Winner:Average"]}


def settings(label):
    source = label.removesuffix("First")
    module, extras = MODELS[source]
    cfg = dict(L.DEFAULT, tokens=16, clip=4, block=8, window=32, joint=1, wide=1)
    cfg.update(extras)
    return source, module, 1 if label != source else cfg.get("refine_steps", 1), cfg


def sources(number, world, data, out):
    roots = {}
    if number == 181:
        roots = {name: data/"exp_00180"/world for name in ARMS[180]}
    if number in (184, 188):
        roots["Eight"] = data/("exp_00161" if world=="discs" else "exp_00171")
    roots.update({name: out/world for name in ARMS[number]})
    return roots


def contrast(left, right, n):
    """Exact decisions, including at the 3 percentage point boundary."""
    if left.shape != right.shape or left.shape != (4, 2, 6) or n.shape != (4, 1) or np.any(n<=0):
        raise ValueError("Need six complete paired checkpoints and one denominator per exam")
    counts = []
    for scores in (left, right):
        h = scores*n[..., None]
        np.testing.assert_allclose(h, np.rint(h), atol=1e-10, rtol=0)
        counts.append(np.rint(h).astype(int))
    gaps = counts[0]-counts[1]
    delta = gaps.mean(2)/n
    return dict(delta=delta.tolist(), mean=delta.mean(0).tolist(), verdict=CC.verdict(gaps, n),
                omissions=[CC.verdict(np.delete(gaps, k, 2), n) for k in range(6)])


def comparisons(number, world, values):
    results = {}
    for pair in CONTRASTS[number]:
        left, right = pair.split(":")
        for field in (("food", "centre") if world == "discs" else ("ball",)):
            for i, tick in enumerate(TICKS[:3]):
                n = np.full((4, 1), 512) if world=="discs" else values[left]["n"][:, 0, 0, i, None]
                results[f"{left} minus {right} {field} +{tick}"] = contrast(
                    values[left][field][:, :, -6:, i], values[right][field][:, :, -6:, i], n)
    return results


def elapsed(root, arm, seed, steps):
    run = root / f"{settings(arm)[0]}_s{seed}"
    timing = {r["step"]:r["time"] for r in map(json.loads, (run/"metrics.jsonl").read_text().splitlines())}
    return np.array([timing[t] for t in steps])


def by_time(roots, steps, field, values):
    rows = []
    for seed in (1, 2):
        times = {a:elapsed(root, a, seed, steps) for a, root in roots.items()}
        shortest = min(t[-1] for t in times.values())
        for arm, t in times.items():
            k = np.argmin(abs(t-shortest))
            row = values[arm][field][:, seed-1, k].mean(0)
            rows.append([arm, seed, f"{t[-1]/60:.1f}", steps[k], f"{t[k]/60:.1f}",
                         *(f"{100*r:.2f}" for r in row[:3])])
    section("Nearest scored save to the shortest final run per seed",
            ["Arm", "Seed", "Total min", "Tick", "Min", "+8 (%)", "+16 (%)", "+32 (%)"], rows)
    print("GPU contention and checkpoint spacing limit this descriptive comparison. Early exits share training.\n")


def tables(number, world, roots, dest, steps):
    helper = FT if world == "discs" else CT
    data = helper.collect(roots, steps)
    results = comparisons(number, world, data)
    raw = {arm+"_"+k:v for arm, rows in data.items() for k, v in rows.items()}
    np.savez_compressed(dest/("forecast.npz" if world=="discs" else "court.npz"), **raw, ticks=TICKS, steps=steps)
    (dest/"decisions.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    field = "food" if world == "discs" else "ball"
    with (dest/"tables.md").open("w") as f, redirect_stdout(f):
        section("Position within two pixels at +32 (%)", ["Arm", "Seed", *(f"{t//1000}k" for t in steps)],
                [[a, j+1, *(f"{x*100:.2f}" for x in d[field][:, j, :, 2].mean(0))]
                 for a, d in data.items() for j in range(2)])
        if number == 181:
            interaction = (data["MaskQuad"][field]-data["Quad"][field])-(data["Mask"][field]-data["Eight"][field])
            section("Change in the masking effect with four passes (pp)", ["Seed", *[f"+{t}" for t in TICKS]],
                    [[j+1, *(f"{x*100:+.2f}" for x in interaction[:, j, -6:].mean((0, 1)))] for j in range(2)])
        by_time(roots, steps, field, data)
        helper.report(data, results, steps)


def training(world, roots, steps):
    config = "W1_discs.json" if world == "discs" else "W1_breakout.json"
    env = json.loads((Path(__file__).parent/"configs"/config).read_text())["env"]
    if world == "discs":
        env["renew"] = 500
    for seed in (1, 2):
        inputs = None
        for arm, root in roots.items():
            source, module, _, cfg = settings(arm)
            if source != arm:
                continue
            run = root/f"{arm}_s{seed}"
            info = json.loads((run/"info.json").read_text())
            np.testing.assert_equal(info["config"], dict(env=env, model=cfg, online=dict(steps=steps[-1], batch=8, watch=1)))
            if info["seed"] != seed or run.with_suffix(".status").read_text().strip() != "0":
                raise ValueError(f"Unfinished or wrong training run {run}")
            period = 10000 if steps[-1] == 240000 else 5000
            for tick in range(0, steps[-1]+1, period):
                checkpoint = run/f"ckpt_{tick:08d}.pt"
                if not checkpoint.is_file() or not checkpoint.stat().st_size:
                    raise ValueError(f"Missing checkpoint {checkpoint}")
            np.testing.assert_equal(info["params"], FC.initial(run, seed, module, cfg, None))
            stream = LC.inputs(run, steps[-1])
            if inputs is not None:
                np.testing.assert_array_equal(inputs, stream)
            inputs = stream
            LC.same_weights(run/"ckpt_final.pt", run/f"ckpt_{steps[-1]:08d}.pt")
        if "Feed" in roots:
            left, right = [roots[a]/f"{a}_s{seed}"/"replay.sha256" for a in ("Feed", "Align")]
            np.testing.assert_equal(left.read_text(), right.read_text())
    return env


def fixed_disc(exam):
    e, s = exam.regular()
    first, on, _, kinds = W.on_course(exam, e, s, 100)
    line = W.seen_things(exam, e, s, 100, 2)[0]
    truth = exam.state["pos"][e[:, None], s[:, None]+np.array(TICKS)].transpose(2, 0, 1, 3)
    idx = np.array(TICKS)-1
    return dict(e=e, s=s, ticks=TICKS, kinds=kinds, first=first, straight=on[..., idx],
                line_dist=line[..., idx], truth=truth, rad=exam.rad[e].T)


def verify(number, world, roots, dest, steps, env):
    """Check each record and its hash, then independently apply the paired rule to the counts."""
    disc = world == "discs"
    fields = ("food", "centre") if disc else ("ball",)
    with np.load(dest/("forecast.npz" if disc else "court.npz")) as f:
        summary = dict(f)
    results = json.loads((dest/"decisions.json").read_text())
    np.testing.assert_array_equal(summary["ticks"], TICKS)
    np.testing.assert_array_equal(summary["steps"], steps)
    hits = {(arm, k): np.zeros((4, 2, len(steps), 3), dtype=int) for arm in roots for k in fields}
    totals = np.zeros((4, 3), dtype=int)
    for i, (name, seed) in enumerate(E.EXAMS.items()):
        exam = E.exam_for(env, name)
        fixed = fixed_disc(exam) if disc else CC.fixed_inputs(exam)
        e, s = fixed["e"], fixed["s"]
        totals[i] = 512 if disc else fixed["available"][0].sum(0)[:3]
        copy_rmse = W.rmse(W.sq(exam.frames[e, s], exam.frames[e, s+1]), len(e)*64**2)
        for arm, root in roots.items():
            source, module, passes, cfg = settings(arm)
            for j in range(2):
                label = f"{arm}_s{j+1}"
                meta = dict(life=label, run=f"{source}_s{j+1}", module=module, passes=passes, model=cfg,
                            training_seed=j+1, exam=name, seed=seed, frames=E.fingerprint(exam),
                            starts=256, ticks=list(TICKS))
                if not disc:
                    meta.update(domain="court")
                for k, step in enumerate(steps):
                    path = root/"exams"/name/f"{label}_{step}"
                    row = (FC if disc else CC).read(path, dict(meta, step=step), fixed, copy_rmse)
                    for key, v in row.items():
                        np.testing.assert_allclose(summary[arm+"_"+key][i, j, k], v, rtol=0, atol=1e-12,
                                                   err_msg=f"{path} {key}")
                    for key in fields:
                        hits[arm, key][i, j, k] = np.rint(totals[i]*np.asarray(row[key][:3]))
        print(world, name, "verified", len(roots)*2*len(steps), "records", flush=True)
    def decision(counts, ns):
        for sign, label in ((1, "ahead"), (-1, "behind")):
            votes = [min(row.sum(1)*sign)*100 >= 3*len(row[0])*n for row, n in zip(counts, ns)]
            if sum(votes) >= 3:
                return label
        return "unresolved"
    for pair in CONTRASTS[number]:
        left, right = pair.split(":")
        for key in fields:
            for i, tick in enumerate(TICKS[:3]):
                result = results[f"{left} minus {right} {key} +{tick}"]
                counts = (hits[left, key]-hits[right, key])[:, :, -6:, i]
                n = totals[:, i]
                delta = counts.mean(2)/n[:, None]
                np.testing.assert_allclose(result["delta"], delta)
                np.testing.assert_allclose(result["mean"], delta.mean(0))
                np.testing.assert_equal(result["verdict"], decision(counts, n))
                np.testing.assert_equal(result["omissions"], [decision(np.delete(counts, k, 2), n) for k in range(6)])
    np.testing.assert_equal(len(results), len(CONTRASTS[number])*len(fields)*3)


def main(action, id, data, out, steps):
    expected = list(range(20000, 240001, 20000)) if id in (180, 181) else list(range(5000, 60001, 5000))
    if steps != expected:
        raise ValueError("Use the registered save schedule")
    for world in ("discs", "court"):
        dest = out/world
        roots = sources(id, world, data, out)
        if action == "tables":
            tables(id, world, roots, dest, steps)
        elif action == "check":
            verify(id, world, roots, dest, steps, training(world, roots, steps))
        elif action == "media":
            import court_media
            import forecast_media
            specs = [f"{a}={r}" for a,r in roots.items() if not a.endswith("First")]
            renderer = forecast_media if world == "discs" else court_media
            renderer.render(dest, dest/"images", specs, steps[-6:])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("tables", "check", "media"))
    p.add_argument("--id", type=int, choices=ARMS, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", nargs="+", type=int, required=True)
    main(**vars(p.parse_args()))
