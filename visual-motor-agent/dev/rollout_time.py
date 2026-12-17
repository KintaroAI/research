"""Task 00195. Compare the nearest saved checkpoints at a common elapsed training time.

Run in dev with CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1.
All additional records go in OUT/elapsed. --check reads them without inference.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np

import court_eval as C
import forecast_eval as F
import rollout_report as R
import wm_measures as W


SAVES = range(10000, 240001, 10000)


def timings(run):
    """Use recorded training seconds at all 10k checkpoint ticks, including unscored saves."""
    if run.with_suffix(".status").read_text().strip() != "0":
        raise ValueError(f"Unfinished training at {run}")
    times = {}
    for row in map(json.loads, (run / "metrics.jsonl").read_text().splitlines()):
        t = row["step"]
        if t in SAVES:
            if t in times or not (run / f"ckpt_{t:08d}.pt").stat().st_size:
                raise ValueError(f"Missing checkpoint or duplicate time at {run} {t}")
            times[t] = row["time"]
    seconds = np.array(list(times.values()))
    if list(times) != list(SAVES) or not np.isfinite(seconds).all() or not (np.diff(np.r_[0, seconds]) > 0).all():
        raise ValueError(f"Expected increasing times for all saved checkpoints at {run}")
    return times


def select(times):
    """Only training time enters selection. Break exact ties toward the earlier checkpoint."""
    budget = min(t[SAVES[-1]] for t in times.values())
    choices = {}
    for arm, t in times.items():
        step = min(t, key=lambda k: (abs(t[k] - budget), k))
        choices[arm] = dict(step=step, seconds=t[step], budget=budget, total=t[SAVES[-1]])
    return choices


def location(root, out, world, label, tick, name):
    # The original series already contains the even multiples of 10k.
    folder = root if tick % 20000 == 0 else out / "elapsed" / world
    return folder / "exams" / name / f"{label}_{tick}"


def worker(job):
    args, world, seed = job
    disc = world == "discs"
    reader = F if disc else C
    check = R.FC if disc else R.CC
    target = "food" if disc else "ball"
    roots = R.sources(181, world, args.data, args.out)
    runs = {a: root / f"{a}_s{seed}" for a, root in roots.items() if not a.endswith("First")}
    choices = select({a: timings(run) for a, run in runs.items()})
    env = json.loads((runs["Eight"] / "info.json").read_text())["config"]["env"]
    records, prepared = {}, {}
    for name in F.EXAMS:
        exam = F.exam_for(env, name)
        fixed = R.fixed_disc(exam) if disc else check.fixed_inputs(exam)
        e, s = exam.regular()
        copy = W.rmse(W.sq(exam.frames[e, s], exam.frames[e, s+1]), len(e)*64**2)
        records[name] = exam, F.fingerprint(exam), fixed, copy
    rows = []
    for arm, root in roots.items():
        source, module, passes, cfg = R.settings(arm)
        run = runs[source]
        selection = choices[source]
        tick = selection["step"]
        label = f"{arm}_s{seed}"
        info = json.loads((run / "info.json").read_text())
        np.testing.assert_equal(info["seed"], seed)
        np.testing.assert_equal(info["config"], dict(env=env, model=cfg,
                                                    online=dict(steps=SAVES[-1], batch=8, watch=1)))
        meta = dict(life=label, run=run.name, module=module, model=cfg, passes=passes, step=tick,
                    batch=64, training_seed=seed, ticks=list(F.TICKS), starts=256)
        if not disc:
            meta["domain"] = "court"
        adapter = None
        scores = {}
        try:
            for name, (exam, mark, fixed, copy) in records.items():
                base = location(root, args.out, world, label, tick, name)
                expected = dict(meta, exam=name, seed=exam.seed, frames=mark)
                if not args.check and tick % 20000 and not F.complete(base, expected):
                    if adapter is None:
                        adapter = F.load_adapter(run, tick, module, passes, device="cpu")
                        np.testing.assert_equal(adapter.model.cfg, cfg)
                    if name not in prepared:
                        prepared[name] = reader.prepare(exam)
                    arrays, summary = reader.score(adapter, exam, prepared=prepared[name])
                    F.save(base, arrays, dict(expected, **summary))
                scores[name] = np.asarray(check.read(base, expected, fixed, copy)[target]).tolist()
            print("Checked", world, label, tick, flush=True)
        finally:
            if adapter is not None:
                adapter.close()
        rows.append(dict(world=world, arm=arm, seed=seed, passes=passes, **selection, scores=scores))
    return rows


def table(rows):
    lines = ["### Position within two pixels at comparable training times (%)", "",
             "| World | Seed | Model | Budget min | Tick | Min | +8 | +16 | +32 | +64 | +100 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        values = np.mean([r["scores"][name] for name in F.EXAMS], axis=0)
        fields = [r["world"], str(r["seed"]), r["arm"], f"{r['budget']/60:.2f}", str(r["step"]),
                  f"{r['seconds']/60:.2f}", *(f"{100*v:.2f}" for v in values)]
        lines.append("| " + " | ".join(fields) + " |")
    lines += ["", "For each world and seed, the budget is the shortest completed training time. "
              "Each run uses its closest 10k save. First exits share the four-pass training run. "
              "Food or active whole-ball scores average the four open recordings equally. "
              "GPU contention and checkpoint spacing limit this descriptive comparison.", ""]
    return "\n".join(lines)


def main(args):
    jobs = [(args, world, seed) for world in ("discs", "court") for seed in (1, 2)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = [row for batch in pool.map(worker, jobs) for row in batch]
    output = args.out / "elapsed"
    results = dict(ticks=list(F.TICKS), rows=rows)
    summary = table(rows)
    if args.check:
        np.testing.assert_equal(json.loads((output / "results.json").read_text()), results)
        np.testing.assert_equal((output / "tables.md").read_text(), summary)
        print("Recounted", len(rows)*len(F.EXAMS), "exam records")
    else:
        output.mkdir(exist_ok=True)
        (output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        (output / "tables.md").write_text(summary)
        print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="vm-00181 root with discs/ and court/")
    p.add_argument("--data", type=Path, default=F.DATA, help="Parent of exp_00180")
    p.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    p.add_argument("--check", action="store_true")
    main(p.parse_args())
