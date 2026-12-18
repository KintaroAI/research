"""Task 00204. Score one frozen model series on both worlds, or summarize all series.

Use --first Court|Discs --arm NAME --seed 1|2 per CPU worker. The Before
reference for each switch comes from Ordinary at step zero. Slow reads the
slow component of Constant. Run --summary after all records are complete.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from clip_tables import table
from court_check import verdict
import worlds_eval as E


SWITCH = 120000
STEPS = (2000, 5000, 10000, 15000, 20000)
ORDERS = ("Court", "Discs")
SPLIT = ("Decay", "Constant")
ARMS = ("Ordinary", *SPLIT, "Slow", "Before")
PAIRS = (("Decay", "Ordinary"), ("Constant", "Ordinary"), ("Constant", "Decay"),
         *((arm, "Before") for arm in ARMS[:-1]))


def env(domain):
    name = {"discs": "discs", "court": "breakout"}[domain]
    path = Path(__file__).resolve().parent / "configs" / f"W1_{name}.json"
    config = json.loads(path.read_text())["env"]
    return dict(config, renew=500) if domain == "discs" else config


def marks(mixed):
    """Use the same open recordings as the original two-world comparison."""
    refs = {d: {} for d in E.DOMAINS}
    for d in E.DOMAINS:
        for path, meta in E.records(mixed, None, d, "Mixed", 1, E.STEPS[0]):
            if not E.complete(path, meta):
                raise ValueError(f"Missing or damaged vm-00170 reference at {path}")
            refs[d][meta["exam"]] = json.loads(path.with_suffix(".json").read_text())["frames"]
    return refs


def steps(arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm}")
    return (0,) if arm == "Before" else STEPS


def training_arm(arm):
    return {"Before": "Ordinary", "Slow": "Constant"}.get(arm, arm)


def source(out, first, arm, seed):
    if first not in ORDERS or arm not in ARMS or seed not in (1, 2):
        raise ValueError("Unexpected order, arm or seed")
    path = out / f"{first}_{training_arm(arm)}_s{seed}"
    return path / "slow" if arm == "Slow" else path


def records(out, first, domain, arm, seed, step, fingerprints):
    if domain not in E.DOMAINS or step not in steps(arm):
        raise ValueError(f"Unexpected recording or checkpoint for {domain} {arm} {step}")
    label = f"{first}_{arm}_s{seed}"
    run = source(out, first, training_arm(arm), seed)
    for name, exam_seed in E.EXAMS.items():
        path = out / "exams" / domain / name / f"{label}_{step}"
        meta = dict(first=first, arm=arm, domain=domain, life=label, run=run.name,
                    step=step, global_step=SWITCH + step, exposure=SWITCH if first.lower() == domain else step,
                    exam=name, seed=exam_seed, training_seed=seed, starts=256, ticks=list(E.TICKS),
                    batch=E.BATCH, frames=fingerprints[domain][name])
        yield path, meta


def adapter(out, first, arm, seed, step):
    if step not in steps(arm):
        raise ValueError(f"Unexpected checkpoint for {arm} at {step}")
    run = source(out, first, training_arm(arm), seed)
    info = json.loads((run / "info.json").read_text())
    new = "court" if first == "Discs" else "discs"
    expected = dict(first=first, new=new, seed=seed, arm=training_arm(arm), new_steps=STEPS[-1])
    if any(info.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Wrong training run at {run}")
    model = dict(E.L.DEFAULT, clip=4, joint=1, wide=1, window=32, block=8, tokens=16, size=64)
    expected_config = dict(env=env("discs"), court=env("court"), model=model,
                           online=dict(steps=SWITCH, batch=model["batch"], watch=1))
    np.testing.assert_equal(info["config"], expected_config, err_msg=str(run))
    a = E.L.Latent(source(out, first, arm, seed), step=step, device="cpu")
    np.testing.assert_equal(a.model.cfg, model, err_msg=str(run))
    return a


def evaluate(out, first, arm, seed, fingerprints, follow=False):
    """Load each checkpoint once. Each forecast starts with fresh real observations."""
    exams = {}
    for step in steps(arm):
        todo = [(path, meta) for d in E.DOMAINS
                for path, meta in records(out, first, d, arm, seed, step, fingerprints)
                if not E.complete(path, meta)]
        if not todo:
            continue
        if follow:
            run = source(out, first, training_arm(arm), seed)
            E.wait_for_step(run, max(step, 1), STEPS[-1])
        a = adapter(out, first, arm, seed, step)
        try:
            for path, meta in todo:
                d, name = meta["domain"], meta["exam"]
                if (d, name) not in exams:
                    exam = E.exam_for(env(d), name)
                    if E.fingerprint(exam) != meta["frames"] or len(exam.regular()[0]) != meta["starts"]:
                        raise ValueError(f"Unexpected recording for {d} {name}")
                    exams[d, name] = exam
                result = E.score(a, exams[d, name])
                row = E.measure(result, d)
                held = {kind: np.asarray(row[kind]).tolist() for kind in E.KINDS[d]}
                E.save(path, result, dict(meta, held=held))
                print(d, name, path.name, flush=True)
        finally:
            a.close()


def collect(out, fingerprints):
    """Recompute the canonical scores from hashed records, preserving exam and seed axes."""
    data = dict(ticks=E.TICKS, steps=STEPS, switch=SWITCH)
    e = np.repeat(np.arange(E.W.COPIES), len(E.W.STARTS))
    s = np.tile(E.W.STARTS, E.W.COPIES)
    eligible = {}
    for first in ORDERS:
        for d in E.DOMAINS:
            for arm in ARMS:
                shape = (len(E.EXAMS), 2, len(steps(arm)), len(E.TICKS))
                for j, seed in enumerate((1, 2)):
                    for k, step in enumerate(steps(arm)):
                        series = records(out, first, d, arm, seed, step, fingerprints)
                        for i, (path, meta) in enumerate(series):
                            if not E.complete(path, meta):
                                raise ValueError(f"Missing or damaged record at {path}")
                            held = json.loads(path.with_suffix(".json").read_text())["held"]
                            with np.load(path.with_suffix(".npz")) as f:
                                raw = dict(f)
                            for key, value in (("e", e), ("s", s), ("ticks", E.TICKS)):
                                np.testing.assert_array_equal(raw[key], value, err_msg=str(path))
                            mask = np.isfinite(raw["dist"])
                            np.testing.assert_array_equal(mask, eligible.setdefault((d, i), mask), err_msg=str(path))
                            if d == "discs":
                                np.testing.assert_array_equal(np.isfinite(raw["cdist"]), mask, err_msg=str(path))
                            row = E.measure(raw, d)
                            for kind in E.KINDS[d]:
                                np.testing.assert_array_equal(row[kind], held[kind], err_msg=str(path))
                            for name, values in row.items():
                                key = f"{first}_{d}_{arm}_{name}"
                                if key not in data:
                                    data[key] = np.empty(shape, dtype=int if name == "n" else float)
                                data[key][i, j, k] = values
    return data


def compare(left, right, n):
    """Compare paired saves or broadcast one fixed switch score across all five saves."""
    # Each recording has its own denominator. Apply the inclusive 3 pp rule to
    # integer counts so floating-point subtraction cannot defeat an exact tie.
    hits = np.stack(np.broadcast_arrays(left, right)) * n[..., None]
    np.testing.assert_allclose(hits, np.rint(hits), rtol=0, atol=1e-10)
    a, b = np.rint(hits).astype(int)
    gap = a - b
    delta = (left - right).mean(2)
    end = left[..., -1] - right[..., -1]
    return dict(delta=delta.tolist(), mean=delta.mean(0).tolist(), verdict=verdict(gap, n),
                omissions=[verdict(np.delete(gap, k, 2), n) for k in range(len(STEPS))],
                endpoint_delta=end.tolist(), endpoint_mean=end.mean(0).tolist(),
                endpoint=verdict(gap[..., -1:], n))


def gates(comparisons, first, arm):
    """Retention, relative acquisition and absolute acquisition at the 20k endpoint."""
    old = first.lower()
    new = "court" if old == "discs" else "discs"
    return tuple(comparisons[f"{first} {d} {arm} minus {ref} {E.KINDS[d][0]} +16"]["endpoint"]
                 for d, ref in ((old, "Ordinary"), (new, "Ordinary"), (new, "Before")))


def decisions(data):
    comparisons, extension = {}, {}
    for first in ORDERS:
        for d in E.DOMAINS:
            prefix = f"{first}_{d}_"
            counts = data[prefix + "Before_n"][:, :1, :1]
            if np.any(counts <= 0):
                raise ValueError("No eligible targets for a comparison")
            for arm in ARMS:
                n = data[prefix + arm + "_n"]
                np.testing.assert_array_equal(n, np.broadcast_to(counts, n.shape))
            n = data[prefix + "Before_n"][:, :, 0]
            for left, right in PAIRS:
                for field in (("food", "centre") if d == "discs" else ("ball",)):
                    a, b = (data[f"{prefix}{arm}_{field}"] for arm in (left, right))
                    for i, tick in enumerate(E.TICKS[:3]):
                        label = f"{first} {d} {left} minus {right} {field} +{tick}"
                        comparisons[label] = compare(a[..., i], b[..., i], n[..., i])
        extension[first] = {}
        for arm in SPLIT:
            old, new, learning = gates(comparisons, first, arm)
            extension[first][arm] = old == "ahead" and new != "behind" and learning == "ahead"
    extension["extend"] = [arm for arm in SPLIT if any(extension[first][arm] for first in ORDERS)]
    return dict(comparisons=comparisons, extension=extension)


def report(data, results):
    comparisons, extension = results["comparisons"], results["extension"]
    print("# Fast consolidation\n")
    print("Each recording has equal weight. Shares and paired differences use fractions. "
          "Before is the fixed switch model. Slow is the slow component of Constant.\n")
    table("Decision at 20k new ticks, +16", ["First", "Model", "Old vs Ordinary", "New vs Ordinary",
                                            "New vs Before", "Qualifies"],
          [[first, arm, *gates(comparisons, first, arm), extension[first][arm]]
           for first in ORDERS for arm in SPLIT])
    print("Methods qualifying in at least one order include " + ", ".join(extension["extend"]) + ".\n"
          if extension["extend"] else "No method qualifies in either order.\n")
    print("The five-save mean describes the trajectory. Stable counts matching leave-one-out "
          "decisions out of five. Only the endpoint determines whether to extend.\n")
    table("Paired differences", ["Comparison", "Mean s1", "Mean s2", "Mean rule", "Stable",
                                 "20k s1", "20k s2", "20k rule"],
          [[label, *v["mean"], v["verdict"], v["omissions"].count(v["verdict"]),
            *v["endpoint_mean"], v["endpoint"]] for label, v in comparisons.items()])
    for first in ORDERS:
        for d in E.DOMAINS:
            name = f"{first} first, {d} ({'old' if d == first.lower() else 'new'})"
            primary, second = E.KINDS[d]
            fields = [primary, second, "lost", "second_lost", "rmse", "n"]
            if d == "discs":
                fields.append("centre")
            table(f"{name} across saves", ["Model", "Seed", "Tick", *fields],
                  [[arm, j+1, h, *(data[f"{first}_{d}_{arm}_{k}"][:, j, :, i].mean() for k in fields)]
                   for arm in ARMS for j in range(2) for i, h in enumerate(E.TICKS)])
            for i, h in enumerate(E.TICKS):
                rows = []
                for arm in ARMS:
                    values = data[f"{first}_{d}_{arm}_{primary}"][..., i].mean(0)
                    for j, row in enumerate(values):
                        cells = [*row, *(["—"] * len(STEPS))] if arm == "Before" else ["—", *row]
                        rows.append([arm, j+1, *cells])
                table(f"{name} {primary} +{h}", ["Model", "Seed", "Switch", *STEPS], rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    p.add_argument("--first", choices=ORDERS)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--seed", type=int, choices=(1, 2))
    p.add_argument("--follow", action="store_true")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args(argv)
    if args.summary:
        if args.first or args.arm or args.seed or args.follow:
            p.error("Use --summary separately from scoring")
        data = collect(args.out, marks(args.mixed))
        results = decisions(data)
        np.savez_compressed(args.out / "worlds.npz", **data)
        (args.out / "decisions.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        report(data, results)
    elif args.first and args.arm and args.seed:
        evaluate(args.out, args.first, args.arm, args.seed, marks(args.mixed), args.follow)
    else:
        p.error("Use --summary or supply --first, --arm and --seed")


if __name__ == "__main__":
    main()
