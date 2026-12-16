"""Task 00184. Compare interleaved, sequential and separate models on the open exams.

Use --seed N --follow during training and --summary after both CPU workers finish.
Records use the actual checkpoint in their filename and the matched global tick
in their metadata. Separate's final court score is also Sequence's before-switch score.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch

from clip_eval import DATA, EXAMS, exam_for, fingerprint
from clip_tables import table
from forecast_eval import TICKS, complete, save, wait_for_step
from long_clip_tables import compare
import latent_wm as L
import twins as TW
import wm_measures as W


STEPS = tuple(range(140000, 240001, 20000))
SEPARATE_STEPS = tuple(t // 2 for t in STEPS)
ARMS = ("Mixed", "Sequence", "Separate")
DOMAINS = ("discs", "court")
KINDS = {"discs": ("food", "poison"), "court": ("ball", "paddle")}
BATCH = 64


def source(out, discs, domain, arm, seed, step):
    """Resolve a global comparison tick to its source run directory and checkpoint."""
    if domain not in DOMAINS or arm not in ARMS or step not in STEPS:
        raise ValueError("Expected a registered world, arm and comparison tick")
    if arm == "Separate":
        run = discs / f"Four_s{seed}" if domain == "discs" else out / f"Sequence_s{seed}"
        return run, step // 2
    return out / f"{arm}_s{seed}", step


def make_exam(config, domain, name):
    env = config[{"discs": "env", "court": "court"}[domain]]
    if name not in EXAMS or env["kind"] != ("watch" if domain == "discs" else "breakout"):
        raise ValueError("Expected an open exam for the specified world")
    return exam_for(env, name)


def read_tick(exam, e, t, frame):
    """Keep the reader's NaN distance when the ball is unavailable."""
    dist, found, kinds = W.read_things(exam, e, t - 1, frame[:, None])
    row = dict(dist=dist[..., 0], found=found[..., 0])
    if exam.kind == "watch":
        values = [TW.centre(frame, thing)[:2] for thing in exam.things(e, t)]
        row["cdist"], row["cfound"] = map(np.stack, zip(*values))
    return row, kinds


@torch.inference_mode()
def score(adapter, exam):
    """Show 64 observations and retain five offsets from one continuous rollout."""
    e, s = exam.regular()
    if exam.seed not in EXAMS.values() or s.min() + 1 < 64 or s.max() + TICKS[-1] >= exam.T:
        raise ValueError("Expected an open exam with complete observation and forecast windows")
    predicted = np.empty((len(e), len(TICKS), exam.S, exam.S), dtype=np.uint8)
    for j in range(0, len(e), BATCH):
        chunk = slice(j, j + BATCH)
        images, _ = W.dreams(adapter, exam, e[chunk], s[chunk], TICKS[-1], warm=64)
        predicted[chunk] = images[:, np.array(TICKS) - 1]
    truth = exam.frames[e[:, None], s[:, None] + np.array(TICKS)]
    with ThreadPoolExecutor(max_workers=len(TICKS)) as pool:
        jobs = [pool.submit(read_tick, exam, e, s + h, predicted[:, i]) for i, h in enumerate(TICKS)]
        readings = [job.result() for job in jobs]
    arrays = dict(e=e, s=s, ticks=TICKS, kinds=np.array(readings[0][1]), sq=W.sq(predicted, truth))
    for key in readings[0][0]:
        arrays[key] = np.stack([row[key] for row, _ in readings], axis=-1)
    return arrays


def records(out, discs, domain, arm, seed, step):
    run, actual = source(out, discs, domain, arm, seed, step)
    exposure = step // 2
    if arm == "Sequence":
        exposure = 120000 if domain == "court" else step - 120000
    label = f"{arm}_s{seed}"
    for name, exam_seed in EXAMS.items():
        base = out / "exams" / domain / name / f"{label}_{actual}"
        meta = dict(domain=domain, life=label, run=run.name, step=actual, global_step=step, exposure=exposure,
                    exam=name, seed=exam_seed, training_seed=seed, starts=256, ticks=list(TICKS), batch=BATCH)
        yield base, meta


def evaluate(out, discs, seeds, marks, follow):
    # The archived disc checkpoints are ready first. Each new model is loaded once per save.
    jobs = [("Separate", (domain,), t) for domain in DOMAINS for t in STEPS]
    jobs += [(arm, DOMAINS, t) for t in STEPS for arm in ("Mixed", "Sequence")]
    exams = {}
    for arm, domains, step in jobs:
        for seed in seeds:
            todo = [(path, meta) for domain in domains
                    for path, meta in records(out, discs, domain, arm, seed, step) if not complete(path, meta)]
            if not todo:
                continue
            run, actual = source(out, discs, domains[0], arm, seed, step)
            if follow and run.name != f"Four_s{seed}":
                wait_for_step(run, actual, STEPS[-1])
            started = time.monotonic()
            info = json.loads((run / "info.json").read_text())
            if info["seed"] != seed or run.name != f"{info.get('schedule', 'four').title()}_s{seed}":
                raise ValueError(f"Unexpected run or seed at {run}")
            cfg = info["config"]
            adapter = L.Latent(run, actual, device="cpu")
            try:
                for key, value in cfg["model"].items():
                    np.testing.assert_equal(adapter.model.cfg[key], value, err_msg=str(run))
                for path, meta in todo:
                    domain, name = meta["domain"], meta["exam"]
                    if (domain, name) not in exams:
                        exam = make_exam(cfg, domain, name)
                        mark = fingerprint(exam)
                        if mark != marks[domain].setdefault(name, mark) or len(exam.regular()[0]) != 256:
                            raise ValueError(f"Unexpected recording for {domain} {name}")
                        exams[domain, name] = exam
                    a = score(adapter, exams[domain, name])
                    summary = W.hold_summary(a["dist"], a["found"], a["kinds"])
                    held = {kind: values["held"] for kind, values in summary.items()}
                    save(path, a, dict(meta, frames=marks[domain][name], held=held))
                    print("Scored", domain, name, path.name, flush=True)
            finally:
                adapter.close()
            print(run.name, actual, len(todo), "records", f"{time.monotonic()-started:.1f}s", flush=True)


def measure(a, domain):
    """Use available positions as the denominator for both held and missing objects."""
    primary, other = KINDS[domain]
    dist, found, kinds = a["dist"], a["found"], a["kinds"]
    if set(kinds) != {primary, other} or np.any(found & np.isnan(dist)):
        raise ValueError(f"Inconsistent object readings in {domain}")
    scores = W.hold_summary(dist, found, kinds)
    values = {kind: scores[kind]["held"] for kind in (primary, other)}
    values.update(lost=scores[primary]["lost"], second_lost=scores[other]["lost"],
                  n=np.isfinite(dist[kinds == primary]).sum((0, 1)), rmse=np.sqrt(a["sq"].mean(0) / 64**2))
    if domain == "discs":
        values["centre"] = W.hold_summary(a["cdist"], a["cfound"], kinds)["food"]["held"]
    return values


def collect(out, discs, marks):
    data = dict(ticks=TICKS, steps=STEPS, separate_steps=SEPARATE_STEPS)
    shape = (len(EXAMS), 2, len(STEPS), len(TICKS))
    for domain in DOMAINS:
        for arm in ARMS:
            for j, seed in enumerate((1, 2)):
                for k, step in enumerate(STEPS):
                    for i, (path, meta) in enumerate(records(out, discs, domain, arm, seed, step)):
                        marker = json.loads(path.with_suffix(".json").read_text())
                        meta["frames"] = marks[domain].setdefault(meta["exam"], marker["frames"])
                        if not complete(path, meta):
                            raise ValueError(f"Missing or damaged record {path}")
                        with np.load(path.with_suffix(".npz")) as f:
                            a = dict(f)
                        np.testing.assert_array_equal(a["e"], np.repeat(np.arange(W.COPIES), len(W.STARTS)))
                        np.testing.assert_array_equal(a["s"], np.tile(W.STARTS, W.COPIES))
                        np.testing.assert_array_equal(a["ticks"], TICKS)
                        row = measure(a, domain)
                        for kind in KINDS[domain]:
                            np.testing.assert_array_equal(row[kind], marker["held"][kind], err_msg=str(path))
                        for key, value in row.items():
                            field = f"{domain}_{arm}_{key}"
                            if field not in data:
                                data[field] = np.empty(shape, dtype=int if key == "n" else float)
                            data[field][i, j, k] = value
    return data


def decisions(data):
    result = {}
    for domain, fields in (("discs", ("food", "centre")), ("court", ("ball",))):
        for field in fields:
            for i, h in enumerate(TICKS[:2]):
                mixed, sequence, separate = [data[f"{domain}_{arm}_{field}"][..., i] for arm in ARMS]
                for other, values in (("Separate", separate), ("Sequence", sequence)):
                    result[f"{domain} Mixed minus {other} {field} +{h}"] = compare(mixed, values, paired=True)
                if domain == "court":
                    # Only the post-switch save varies. Every omission retains the same pre-switch reference.
                    before = np.broadcast_to(separate[:, :, -1:], sequence.shape)
                    result[f"court Sequence minus Pre ball +{h}"] = compare(sequence, before, paired=True)
    return result


def report(data, comparisons):
    print("# Two watched worlds\n\nShares run from zero to one. Each mean weights the four exams equally.\n")
    table("Six-save paired differences", ["Comparison", "Seed 1", "Seed 2", "Rule", "Omissions agreeing"],
          [[name, *v["mean"], v["verdict"], v["omissions"].count(v["verdict"])] for name, v in comparisons.items()])
    for domain in DOMAINS:
        primary, other = KINDS[domain]
        fields = [primary, other, "lost", "second_lost", "rmse", "n"]
        if domain == "discs":
            fields.append("centre")
        table(f"{domain.title()} over six saves", ["Model", "Seed", "Tick", *fields],
              [[arm, j+1, h, *(data[f"{domain}_{arm}_{field}"][:, j, :, i].mean() for field in fields)]
               for arm in ARMS for j in range(2) for i, h in enumerate(TICKS)])
        table(f"{primary.title()} at matched final exposures", ["Model", "Seed", *TICKS],
              [[arm, j+1, *data[f"{domain}_{arm}_{primary}"][:, j, -1].mean(0)] for arm in ARMS for j in range(2)])
    pre = data["court_Separate_ball"][:, :, -1].mean(0)
    after = data["court_Sequence_ball"].mean(0)
    table("Ball positions before and after switching to discs",
          ["Seed", "Tick", "Before at 120k", "140k–240k mean", "After at 240k", "240k minus 120k"],
          [[j+1, h, pre[j, i], after[j, :, i].mean(), after[j, -1, i], after[j, -1, i] - pre[j, i]]
           for j in range(2) for i, h in enumerate(TICKS)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--discs", type=Path, default=DATA / "exp_00159")
    p.add_argument("--reference", type=Path, default=DATA / "exp_00154")
    p.add_argument("--seed", type=int, choices=(1, 2))
    p.add_argument("--follow", action="store_true")
    p.add_argument("--summary", action="store_true", help="Collect the completed scores for both seeds")
    args = p.parse_args()
    marks = dict(discs={name: json.loads((args.reference / "exams" / name / "BW_s1_60000.json").read_text())["frames"]
                        for name in EXAMS}, court={})
    if args.summary:
        data = collect(args.out, args.discs, marks)
        results = decisions(data)
        np.savez_compressed(args.out / "worlds.npz", **data)
        (args.out / "decisions.json").write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")
        report(data, results)
    else:
        evaluate(args.out, args.discs, (args.seed,) if args.seed else (1, 2), marks, args.follow)
