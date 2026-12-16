"""Task 00192. Court forecasts after missing inputs, with the same swaps and resets as vm-00168."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from clip_eval import DATA, EXAMS, exam_for, fingerprint
from clip_tables import table
from court_eval import ENV, MARKS, KINDS
from court_check import verdict
from forecast_eval import complete, save, wait_for_step
from long_clip_tables import compare
import latent_wm
from memory_check import interventions
import memory_probe as P
import memory_wm
import wm_measures as W


def score(model, arm, exam, step):
    if exam.kind != "breakout" or exam.seed not in EXAMS.values():
        raise ValueError("Expected an open scripted court exam")
    e, s = exam.regular()
    partner = P.partners(e, s)
    inputs = torch.from_numpy(exam.frames[e[:, None], s[:, None]+np.arange(-63, 1)])
    frames, checks = P.predict(model, inputs, partner, arm, step == P.STEPS[-1])
    a = dict(e=e, s=s, partner=partner, gaps=P.GAPS, kinds=KINDS, **checks)
    for prefix, group in frames.items():
        gaps = P.INTERVENTIONS if prefix else P.GAPS
        rows = []
        for gap in gaps:
            target = s + gap + 8
            truth = exam.frames[e, target]
            image = group[gap]
            d, f, kinds = W.read_things(exam, e, target-1, image[:, None])
            assert tuple(kinds) == KINDS
            rows.append(dict(dist=d[..., 0], found=f[..., 0], sq=W.sq(image, truth),
                             other_sq=W.sq(image, truth[partner])))
        for field in rows[0]:
            a[prefix+field] = np.stack([row[field] for row in rows], axis=-1)
    return a


def evaluate(out, single, seed, follow):
    exams = {}
    for step in P.STEPS:
        for arm in ("Single", "Carry", "Recent"):
            pending = [(p, m) for p, m in P.records(out, MARKS, arm, seed, step) if not complete(p, m)]
            if not pending:
                continue
            run = (single if arm == "Single" else out) / f"{arm}_s{seed}"
            if follow and arm != "Single":
                wait_for_step(run, step, P.STEPS[-1])
            info = json.loads((run / "info.json").read_text())
            cfg = info["config"]
            if info["seed"] != seed or cfg.get("court", cfg["env"]) != ENV:
                raise ValueError(f"Unexpected court stream or seed for {run}")
            if arm == "Single" and info["schedule"] != "sequence":
                raise ValueError("Expected the court-only prefix")
            load = latent_wm.load if arm == "Single" else memory_wm.load
            model = load(run / f"ckpt_{step:08d}.pt", device="cpu")
            np.testing.assert_equal(model.cfg, cfg["model"])
            assert model.cfg.get("memory", "single") == arm.lower()
            for path, meta in pending:
                name = meta["exam"]
                if name not in exams:
                    exam = exam_for(ENV, name)
                    np.testing.assert_equal(fingerprint(exam), MARKS[name])
                    exams[name] = exam
                save(path, score(model, arm, exams[name], step), meta)
            print(run.name, step, "checked", len(pending), "exams", flush=True)


def measure(a, prefix, check):
    d, f = a[prefix+'dist'], a[prefix+'found']
    sq, other = a[prefix+'sq'], a[prefix+'other_sq']
    n = np.isfinite(d).sum(1)
    assert tuple(a["kinds"]) == KINDS and n.min() > 0
    if check:
        summary = W.hold_summary(d, f, a["kinds"])
        return dict(ball=summary["ball"]["held"], paddle=summary["paddle"]["held"],
                    lost=summary["ball"]["lost"], n=n[0],
                    rmse=[W.rmse(col, 4096*len(col)) for col in sq.T],
                    own=(1+np.sign(other-sq).mean(0))/2, tie=(sq == other).mean(0))
    hit = (f & (d <= W.HOLD)).sum(1) / n
    return dict(ball=hit[0], paddle=hit[1], n=n[0], lost=(np.isfinite(d[0]) & ~f[0]).sum(0)/n[0],
                rmse=np.sqrt(sq.mean(0)/4096), own=((sq < other)+.5*(sq == other)).mean(0),
                tie=(sq == other).mean(0))


def collect(out, check=False):
    data = dict(gaps=np.array(P.GAPS), steps=np.array(P.STEPS), intervention_gaps=np.array(P.INTERVENTIONS))
    for arm in P.ARMS:
        for j, seed in enumerate((1, 2)):
            for k, step in enumerate(P.STEPS):
                for i, (path, meta) in enumerate(P.records(out, MARKS, arm, seed, step)):
                    if not complete(path, meta):
                        raise ValueError(f"Missing or damaged probe {path}")
                    with np.load(path.with_suffix(".npz")) as file:
                        a = dict(file)
                    np.testing.assert_array_equal(a["gaps"], P.GAPS)
                    np.testing.assert_array_equal(a["partner"], P.partners(a["e"], a["s"]))
                    changes = arm != "Single" and step == P.STEPS[-1]
                    if changes:
                        np.testing.assert_equal(a["swap_equal"].all() and a["reset_equal"].all(), True)
                        data.setdefault(arm+"_different", np.empty((4, 2, 2)))[i,j] = interventions(a)
                    for prefix in (("", "swap_", "reset_") if changes else ("",)):
                        shape, idx = ((4, 2, 2), (i,j)) if prefix else ((4, 2, 6, 5), (i,j,k))
                        for field, value in measure(a, prefix, check).items():
                            data.setdefault(arm+"_"+prefix+field, np.empty(shape))[idx] = value
    return data


def decisions(data):
    results = {}
    for ref in ("Recent", "Single"):
        np.testing.assert_array_equal(data["Carry_n"], data[ref+"_n"])
        for i, gap in enumerate(P.GAPS):
            values = [data[arm+"_ball"][..., i] for arm in ("Carry", ref)]
            item = compare(*values, paired=True)
            n = data["Carry_n"][:, :, :, i]
            np.testing.assert_array_equal(n, np.broadcast_to(n[:, :1, :1], n.shape))
            delta = np.rint((values[0]-values[1])*n).astype(int)
            totals = n[:, :, 0].astype(int)
            item["verdict"] = verdict(delta, totals)
            item["omissions"] = [verdict(np.delete(delta, k, 2), totals) for k in range(6)]
            results[f"Carry minus {ref} ball gap {gap}"] = item
    return results


def report(data, pairs):
    table("Ball position differences in percentage points", ["Comparison", "Seed 1", "Seed 2", "Rule", "Stable"],
          [[k, *(f"{100*m:+.2f}" for m in d["mean"]), d["verdict"], str(d["omissions"].count(d["verdict"]))+"/6"]
           for k,d in pairs.items()])
    fields = ("ball", "paddle", "lost", "rmse", "own", "n")
    table("Eight frames after each gap, six saves", ["Model","Seed","Gap","Offset",*fields],
          [[arm, j+1, g, g+8, *(data[arm+"_"+k][:,j,:,i].mean() for k in fields)]
           for arm in P.ARMS for j in (0,1) for i,g in enumerate(P.GAPS)])
    rows = []
    for arm in ("Carry","Recent"):
        for j in range(2):
            for i,g in enumerate(P.INTERVENTIONS):
                for pre in ("", "swap_", "reset_"):
                    idx = (slice(None),j,i) if pre else (slice(None),j,-1,P.GAPS.index(g))
                    rows.append([arm, j+1, g, pre.rstrip("_") or "original",
                                 *(data[arm+"_"+pre+k][idx].mean() for k in fields),
                                 "—" if pre else data[arm+"_different"][:,j,i].mean()])
    table("Paired histories at 120k", ["Model","Seed","Gap","State",*fields,"Distinct"], rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--single", type=Path, default=DATA/"exp_00175")
    p.add_argument("--follow", action="store_true")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--seed", type=int, choices=(1,2))
    group.add_argument("--summary", action="store_true")
    group.add_argument("--check", action="store_true")
    args = p.parse_args()
    out = args.out
    if args.seed:
        evaluate(out, args.single, args.seed, args.follow)
    else:
        data = collect(out, args.check)
        pairs = decisions(data)
        if args.check:
            with np.load(out/"probe.npz") as saved:
                assert set(saved) == set(data)
                for k,v in data.items():
                    np.testing.assert_allclose(saved[k], v, rtol=0, atol=1e-12, err_msg=k)
            assert json.loads((out/"probe_decisions.json").read_text()) == pairs
            print("Recounted 144 court gap records and 10 decisions with 60 paired omissions")
        else:
            np.savez_compressed(out/"probe.npz", **data)
            (out/"probe_decisions.json").write_text(json.dumps(pairs, indent=2, allow_nan=False)+"\n")
            report(data, pairs)
