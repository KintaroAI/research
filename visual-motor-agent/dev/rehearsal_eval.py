"""CPU scores for the shared masking and sequential rehearsal experiments.

Use one --arm and --seed per worker. --summary reads the completed records.
All switches are scored on their original world once, with one fixed reference.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from clip_tables import table
from court_check import verdict
from long_clip_tables import compare
import regular_wm
import rehearsal as R
import worlds_eval as E


SHARED = ("Shared", "Mixed", "Mask")
GROUPS = dict(shared=SHARED, rehearsal=(*R.ORDERS, *R.BRANCHES))


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("study", choices=GROUPS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    for domain in E.DOMAINS:
        p.add_argument("--" + domain, type=Path, default=E.DATA / "exp_00180" / domain)
    return p


def domains(arm):
    return (arm.lower(),) if arm in R.ORDERS else E.DOMAINS


def steps(arm):
    if arm in R.ORDERS:
        return (R.LENGTH,)
    return E.SEPARATE_STEPS if arm == "Mask" else E.STEPS


def source(args, domain, arm, seed):
    if arm not in GROUPS[args.study] or domain not in domains(arm):
        raise ValueError(f"Unexpected source for {args.study}, {domain}, {arm}")
    path = args.mixed if arm == "Mixed" else getattr(args, domain) if arm == "Mask" else args.out
    return path / f"{arm}_s{seed}"


def marks(mixed):
    """Hold the four open recordings fixed from vm-00170."""
    result = {d: {} for d in E.DOMAINS}
    for d in E.DOMAINS:
        for path, meta in E.records(mixed, None, d, "Mixed", 1, E.STEPS[0]):
            if not E.complete(path, meta):
                raise ValueError(f"Missing vm-00170 reference at {path}")
            result[d][meta["exam"]] = json.loads(path.with_suffix(".json").read_text())["frames"]
    return result


def records(out, domain, arm, seed, step, fingerprints):
    if domain not in domains(arm) or step not in steps(arm):
        raise ValueError(f"Wrong exposure for {domain} {arm} {step}")
    label = f"{arm}_s{seed}"
    global_step = 2 * step if arm == "Mask" else step
    if arm in SHARED:
        exposure = global_step // 2
    else:
        exposure = R.LENGTH if arm.startswith(domain.title()) else step - R.LENGTH
    for name, exam_seed in E.EXAMS.items():
        base = out / "exams" / domain / name / f"{label}_{step}"
        meta = dict(domain=domain, life=label, run=label, step=step, global_step=global_step,
                    exposure=exposure, exam=name, seed=exam_seed, training_seed=seed, starts=256,
                    ticks=list(E.TICKS), batch=E.BATCH, frames=fingerprints[domain][name])
        yield base, meta


def adapter(run, arm, seed, step, domain):
    info = json.loads((run / "info.json").read_text())
    cfg = info["config"]
    settings = R.worlds()
    if arm == "Mask":
        if cfg["env"] != settings[domain]:
            raise ValueError(f"Wrong environment at {run}")
    elif cfg["env"] != settings["discs"] or cfg["court"] != settings["court"]:
        raise ValueError(f"Wrong pair of worlds at {run}")
    if info["seed"] != seed or (arm not in ("Mask", "Mixed") and info["arm"] != arm):
        raise ValueError(f"Wrong arm or training seed at {run}")
    if arm == "Mixed" and info.get("schedule") != "mixed":
        raise ValueError(f"Expected alternating training at {run}")
    model = dict(R.L.DEFAULT, **R.T.MODEL)
    masked = arm in ("Mask", "Shared")
    if masked:
        model["perturb"] = "mask"
    np.testing.assert_equal(cfg["model"], model, err_msg=str(run))
    cls = regular_wm.Latent if masked else R.L.Latent
    a = cls(run, step=step, device="cpu")
    np.testing.assert_equal(a.model.cfg, model, err_msg=str(run))
    return a


def evaluate(args, arm, seed, fingerprints):
    """Reuse the original raw Mixed readings, scoring all new checkpoints on CPU."""
    exams = {}
    for step in steps(arm):
        groups = [(d,) for d in E.DOMAINS] if arm == "Mask" else [domains(arm)]
        for group in groups:
            run = source(args, group[0], arm, seed)
            todo = [(p, meta) for d in group for p, meta in records(args.out, d, arm, seed, step, fingerprints)
                    if not E.complete(p, meta)]
            if not todo:
                continue
            if args.follow and arm != "Mixed":
                E.wait_for_step(run, step, steps(arm)[-1])
            a = None if arm == "Mixed" else adapter(run, arm, seed, step, group[0])
            try:
                for path, meta in todo:
                    d, name = meta["domain"], meta["exam"]
                    if arm == "Mixed":
                        original = args.mixed / path.relative_to(args.out)
                        if not E.complete(original, meta):
                            raise ValueError(f"Missing or damaged Mixed scores at {original}")
                        with np.load(original.with_suffix(".npz")) as f:
                            result = dict(f)
                    else:
                        if (d, name) not in exams:
                            exam = E.exam_for(R.worlds()[d], name)
                            if E.fingerprint(exam) != meta["frames"] or len(exam.regular()[0]) != 256:
                                raise ValueError(f"Unexpected recording for {d} {name}")
                            exams[d, name] = exam
                        result = E.score(a, exams[d, name])
                    values = E.measure(result, d)
                    held = {k: np.asarray(values[k]).tolist() for k in E.KINDS[d]}
                    E.save(path, result, dict(meta, held=held))
                    print(d, name, path.name, flush=True)
            finally:
                if a is not None:
                    a.close()


def collect(args, fingerprints):
    data = dict(ticks=E.TICKS, steps=E.STEPS, switch=R.LENGTH)
    for arm in GROUPS[args.study]:
        shape = (len(E.EXAMS), 2, len(steps(arm)), len(E.TICKS))
        for d in domains(arm):
            for j, seed in enumerate((1, 2)):
                for k, step in enumerate(steps(arm)):
                    for i, (path, meta) in enumerate(records(args.out, d, arm, seed, step, fingerprints)):
                        if not E.complete(path, meta):
                            raise ValueError(f"Missing or damaged record {path}")
                        held = json.loads(path.with_suffix(".json").read_text())["held"]
                        with np.load(path.with_suffix(".npz")) as f:
                            a = dict(f)
                        np.testing.assert_array_equal(a["e"], np.repeat(np.arange(E.W.COPIES), len(E.W.STARTS)))
                        np.testing.assert_array_equal(a["s"], np.tile(E.W.STARTS, E.W.COPIES))
                        np.testing.assert_array_equal(a["ticks"], E.TICKS)
                        row = E.measure(a, d)
                        for name in E.KINDS[d]:
                            np.testing.assert_array_equal(row[name], held[name], err_msg=str(path))
                        for name, values in row.items():
                            key = f"{d}_{arm}_{name}"
                            if key not in data:
                                data[key] = np.empty(shape, dtype=int if name == "n" else float)
                            data[key][i, j, k] = values
    return data


def pairs(study, d):
    if study == "shared":
        return [("Shared", "Mixed"), ("Shared", "Mask")]
    result = []
    for arm, (first, rate) in R.BRANCHES.items():
        if d == first.lower():
            result.append((arm, first))
        if rate:
            result.append((arm, first + "0"))
    return result


def decisions(study, data):
    result = {}
    for d in E.DOMAINS:
        for left, right in pairs(study, d):
            n = data[f"{d}_{left}_n"]
            totals = n[:, :1, :1]
            for arm in (left, right):
                count = data[f"{d}_{arm}_n"]
                np.testing.assert_array_equal(count, np.broadcast_to(totals, count.shape))
            for field in (("food", "centre") if d == "discs" else ("ball",)):
                for i, tick in enumerate(E.TICKS[:3]):
                    a = data[f"{d}_{left}_{field}"][..., i]
                    b = np.broadcast_to(data[f"{d}_{right}_{field}"][..., i], a.shape)
                    entry = compare(a, b, paired=True)
                    # Decide at the exact integer threshold, including each leave-one-out case.
                    gaps = np.rint((a-b) * n[..., i]).astype(int)
                    denom = n[:, :, 0, i]
                    entry["verdict"] = verdict(gaps, denom)
                    entry["omissions"] = [verdict(np.delete(gaps, k, 2), denom) for k in range(6)]
                    result[f"{d} {left} minus {right} {field} +{tick}"] = entry
    return result


def report(study, data, comparisons):
    print("# Forecasts in two worlds\n")
    print("Shares run from zero to one. Each exam contributes equally. The final column counts agreeing omissions out of six.\n")
    if study == "shared":
        print("Matched world exposure at 70k through 120k. Shared and Mixed have twice as many ticks overall.\n")
    else:
        print("Court and Discs are fixed 120k readings before the switch. Numbers after the name give the percentage of replay slots from that world.\n")
    table("Paired differences", ["Comparison", "Seed 1", "Seed 2", "Rule", "Stable"],
          [[name, *v["mean"], v["verdict"], v["omissions"].count(v["verdict"])] for name, v in comparisons.items()])
    for d in E.DOMAINS:
        primary, other = E.KINDS[d]
        arms = [arm for arm in GROUPS[study] if d in domains(arm)]
        fields = [primary, other, "lost", "second_lost", "rmse", "n"]
        if d == "discs":
            fields.append("centre")
        table(f"{d.title()} mean over comparison saves", ["Model", "Seed", "Tick", *fields],
              [[arm, j+1, h, *(data[f"{d}_{arm}_{k}"][:, j, :, i].mean() for k in fields)]
               for arm in arms for j in range(2) for i, h in enumerate(E.TICKS)])
        table(f"{primary.title()} at the final checkpoint", ["Model", "Seed", *E.TICKS],
              [[arm, j+1, *data[f"{d}_{arm}_{primary}"][:, j, -1].mean(0)] for arm in arms for j in range(2)])
        labels = ([f"{t//1000}k" for t in E.SEPARATE_STEPS] if study == "shared" else
                  ["Switch"] + [f"{t//1000}k" for t in E.STEPS])
        for i, h in enumerate(E.TICKS[:3]):
            rows = []
            for arm in arms:
                for j in range(2):
                    values = data[f"{d}_{arm}_{primary}"][:, j, :, i].mean(0).tolist()
                    if study == "rehearsal":
                        values = values + ["—"]*6 if arm in R.ORDERS else ["—"] + values
                    rows.append([arm, j+1, *values])
            table(f"{primary.title()} at +{h} by checkpoint", ["Model", "Seed", *labels], rows)


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--seed", type=int, choices=(1, 2))
    p.add_argument("--arm")
    p.add_argument("--follow", action="store_true")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    refs = marks(args.mixed)
    if args.summary:
        data = collect(args, refs)
        results = decisions(args.study, data)
        np.savez_compressed(args.out / "worlds.npz", **data)
        (args.out / "decisions.json").write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")
        report(args.study, data, results)
    elif args.arm in GROUPS[args.study] and args.seed:
        evaluate(args, args.arm, args.seed, refs)
    else:
        p.error("Use --summary or supply a valid --arm and --seed")
