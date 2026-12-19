"""Tasks 00211, 00213 and 00214. Evaluate forecasts after fixed-mask training.

Each masked condition has its own output directory. Only the requested arm
writes forecast records. All summaries use archived Short Live scores.
Split also reads Alternating. Routed also reads Split and selects the
checkpoint by the evaluated world, regardless of the most recent visit.
"""
import argparse
from contextlib import closing
from itertools import groupby, product
import json
import os
from pathlib import Path

import numpy as np
import torch

import cadence_eval as C
from cadence_eval import CYCLES, FIRST, TICKS
from cadence_check import MODEL
from clip_tables import table
from consolidation_eval import env, marks
from fixed_mask import MASK_HASH, load_mask
from returns_eval import read_record, wait_for_checkpoint
import worlds_eval as E


CONTROLS = {"Alternating": ("Ordinary",), "Split": ("Ordinary", "Alternating"),
            "Routed": ("Ordinary", "Split")}


def step_at(seed, cycle, last):
    return C.step_at("Short", seed, cycle, last)


def records(out, arm, seed, cycle, last, domain, fingerprints):
    """Every condition uses the exact exposures and forecast starts of Short Live."""
    if arm != "Ordinary" and arm not in CONTROLS:
        raise ValueError(f"Unknown condition {arm}")
    for path, meta in C.records(out, "Short", seed, "Live", cycle, last, domain, fingerprints):
        if arm != "Ordinary":
            run = f"{arm}_s{seed}"
            path = path.with_name(f"{run}_Live_{meta['step']}")
            meta.update(arm=arm, run=run)
            if arm == "Routed":
                meta.update(route=domain, mask_sha256=MASK_HASH)
        yield path, meta


@torch.no_grad()
def check_route(out, path, model, domain):
    """Verify the partition and the effective weights actually used for forecasting."""
    mask, digest = load_mask(out, model)
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if saved.get("domain") != domain or saved.get("mask_sha256") != digest:
        raise ValueError(f"Wrong route or partition at {path}")
    inactive = ~mask if domain == "court" else mask
    weights = torch.nn.utils.parameters_to_vector(model.parameters()).numpy()
    if not np.isfinite(weights).all() or weights[inactive].any():
        raise ValueError(f"Nonfinite or nonzero inactive weights at {path}")


def adapter(out, arm, seed, step, domain=None):
    """Only Routed needs the evaluated world to select the model used for the rollout."""
    if arm == "Ordinary":
        return C.adapter(out, "Short", seed, "Live", step)
    if arm not in CONTROLS or seed not in FIRST or step not in {t for _, _, t in C.snapshots("Short", seed)}:
        raise ValueError("Unexpected mask checkpoint")
    run = out / f"{arm}_s{seed}"
    info = json.loads((run / "info.json").read_text())
    config = dict(model=MODEL, env=env("discs"), court=env("court"),
                  online=dict(steps=CYCLES[-1], batch=MODEL["batch"], watch=1))
    routed = arm == "Routed"
    if routed and domain not in E.DOMAINS:
        raise ValueError("Routed needs the evaluated world")
    view = domain if routed else "Live"
    expected = dict(arm=arm, seed=seed, first=FIRST[seed], kind="latent",
                    views=["court", "discs"] if routed else ["Live"],
                    block=C.BLOCKS["Short"], config=config)
    if routed:
        expected["mask_sha256"] = MASK_HASH
    np.testing.assert_equal({k: info.get(k) for k in expected}, expected, err_msg=str(run))
    model = E.L.Latent(run / view, step, device="cpu")
    np.testing.assert_equal(model.model.cfg, MODEL, err_msg=str(run))
    if routed:
        check_route(out, run / view / f"ckpt_{step:08d}.pt", model.model, domain)
    return model


def evaluate(out, arm, seed, fingerprints, follow=False):
    if arm not in CONTROLS or seed not in FIRST:
        raise ValueError("Only masked runs have new forecasts")
    exams = {}
    for cycle, last, step in C.snapshots("Short", seed):
        todo = [(p, m) for d in E.DOMAINS
                for p, m in records(out, arm, seed, cycle, last, d, fingerprints) if not E.complete(p, m)]
        for route, jobs in groupby(todo, key=lambda item: item[1].get("route")):
            if follow:
                wait_for_checkpoint(out / f"{arm}_s{seed}", route or "Live", step)
            with closing(adapter(out, arm, seed, step, domain=route)) as model:
                for path, meta in jobs:
                    d, name = meta["domain"], meta["exam"]
                    if (d, name) not in exams:
                        exam = E.exam_for(env(d), name)
                        if E.fingerprint(exam) != meta["frames"] or len(exam.regular()[0]) != meta["starts"]:
                            raise ValueError(f"Unexpected recording for {d} {name}")
                        exams[d, name] = exam
                    raw = C.score(model, exams[d, name])
                    readings = C.measure(raw, d)
                    E.save(path, raw, dict(meta, held={kind: readings[kind] for kind in E.KINDS[d]}))
                    print(path.name, d, name, flush=True)


def collect(roots, fingerprints):
    """Axes are recording, seed, cycle and horizon. Share target eligibility across conditions."""
    data, available = dict(ticks=TICKS, cycles=CYCLES), {}
    shape = len(E.EXAMS), len(FIRST), len(CYCLES), len(TICKS)
    for arm, root in roots.items():
        for seed, (k, cycle), last, domain in product(FIRST, enumerate(CYCLES), E.DOMAINS, E.DOMAINS):
            series = records(root, arm, seed, cycle, last, domain, fingerprints)
            for i, (path, meta) in enumerate(series):
                for field, value in read_record(path, meta, available).items():
                    key = f"{arm}_Live_{last}_{domain}_{field}"
                    if key not in data:
                        data[key] = np.empty(shape, dtype=int if field == "n" else float)
                    data[key][i, seed-1, k] = value
    return data


def conclusion(rows, select):
    """Require the same retained skill to lead against every applicable control."""
    outcomes = [{key: select(row) for key, row in four.items()} for four in rows.values()]
    safe = all("behind" not in phase.values() for phase in outcomes)
    ball = all(phase["discs", "court"] == "ahead" for phase in outcomes)
    food = all(phase["court", "discs"] == "ahead" for phase in outcomes)
    return dict(no_deficit=safe, ball=ball, food=food, retention=safe and (ball or food),
                both=safe and ball and food)


def decisions(data, arm):
    comparisons, rows = {}, {}
    for other in CONTROLS[arm]:
        rows[other] = {}
        for last, d in product(E.DOMAINS, repeat=2):
            a, b = (f"{name}_Live_{last}_{d}_" for name in (arm, other))
            n = data[a+"n"][:, :, 0]
            if np.any(n <= 0):
                raise ValueError("Empty target set")
            for key in (a, b):
                counts = data[key+"n"]
                np.testing.assert_array_equal(counts, np.broadcast_to(n[:, :1, None], counts.shape))
            for field in (("food", "centre") if d == "discs" else ("ball",)):
                for i, h in enumerate(TICKS):
                    label = f"{arm} minus {other} after {last} {d} {field} +{h}"
                    row = C.compare(data[a+field][..., i], data[b+field][..., i], n[..., i])
                    comparisons[label] = row
                    if h == 16 and field != "centre":
                        rows[other][last, d] = row
    return dict(arm=arm, controls=list(CONTROLS[arm]), comparisons=comparisons,
                primary=conclusion(rows, lambda row: row["verdict"]),
                endpoint=conclusion(rows, lambda row: row["endpoint"]),
                omissions=[conclusion(rows, lambda row: row["omissions"][k]) for k in range(len(CYCLES))])


def report(data, result):
    print(f"# Forecasts with {result['arm']} updates\n")
    print("Each cycle and recording receives equal weight. Differences are fractions. Last names "
          "the world trained most recently. A retained skill must lead against every listed control. "
          "A deficit on any of the four primary measures rules out a pass.\n")
    checks = [("All cycles", result["primary"]), ("Endpoint", result["endpoint"])]
    checks.extend((f"Omit {t}", row) for t, row in zip(CYCLES, result["omissions"], strict=True))
    table("Retention at +16", ["Cycles", "No deficit", "Ball leads", "Food leads", "Pass", "Both pass"],
          [[name, row["no_deficit"], row["ball"], row["food"], row["retention"], row["both"]] for name, row in checks])
    table("Paired differences", ["Comparison", "Seed 1", "Seed 2", "Decision", *(f"Omit {c}" for c in CYCLES),
                                 "Final seed 1", "Final seed 2", "Final decision"],
          [[label, *r["mean"], r["verdict"], *r["omissions"], *r["endpoint_mean"], r["endpoint"]]
           for label, r in result["comparisons"].items()])
    for d in E.DOMAINS:
        field, other = E.KINDS[d]
        fields = [field, other, "lost", "second_lost", "rmse", "n"]
        if d == "discs":
            fields += ["centre", "area"]
        means, cycles = [], []
        for arm, last, seed in product((*result["controls"], result["arm"]), E.DOMAINS, FIRST):
            key = f"{arm}_Live_{last}_{d}_"
            for i, h in enumerate(TICKS):
                means.append([arm, last, seed, h, *(data[key+f][:, seed-1, :, i].mean() for f in fields)])
            cycles.append([arm, last, seed, *data[key+field][:, seed-1, :, TICKS.index(16)].mean(0)])
        table(f"{d.title()} over three cycles", ["Arm", "Last", "Seed", "Horizon", *fields], means)
        table(f"{field.title()} at +16", ["Arm", "Last", "Seed", *CYCLES], cycles)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=CONTROLS, required=True)
    parser.add_argument("--seed", type=int, choices=FIRST)
    parser.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--ordinary", type=Path)
    parser.add_argument("--other", type=Path)
    args = parser.parse_args(argv)
    if args.summary:
        if args.seed or args.follow or not args.ordinary:
            parser.error("Use --summary with --ordinary and without --seed or --follow")
        if (len(CONTROLS[args.arm]) == 2) != bool(args.other):
            parser.error("Supply --other for Split (Alternating archive) or Routed (Split archive) only")
        roots = {"Ordinary": args.ordinary, args.arm: args.out}
        if args.other:
            roots[CONTROLS[args.arm][1]] = args.other
        data = collect(roots, marks(args.mixed))
        result = dict(decisions(data, args.arm), scores=C.scores(data))
        np.savez_compressed(args.out / "worlds.npz", **data)
        (args.out / "decisions.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        report(data, result)
    else:
        if not args.seed or args.other or args.ordinary:
            parser.error("Use --seed to score a masked run, without control archives")
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
        evaluate(args.out, args.arm, args.seed, marks(args.mixed), args.follow)


if __name__ == "__main__":
    main()
