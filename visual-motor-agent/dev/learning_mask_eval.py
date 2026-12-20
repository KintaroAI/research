"""Task 00216. Score both paths at regular starts, with a single choice per rollout.

Use --run after training each life or add --follow to wait for each pair
of checkpoints during training. Use --summary after all workers finish.
The directory names court and discs identify paths A and B throughout, even
when the cold models have learned different roles.
"""
import argparse
from contextlib import ExitStack, closing
from fractions import Fraction
import hashlib
from itertools import product
import json
import os
from pathlib import Path

import numpy as np
import torch

import auto_mask as A
import auto_mask_forecast as P
import cadence_eval as C
from clip_tables import table
import fixed_mask_eval as F
import learning_mask as M
import worlds_eval as E


def phase(run, step):
    """Return cycle end and last world visited, accounting for the opposite orders."""
    start, _, seed = M.spec(run)
    if step not in M.checkpoints(start):
        raise ValueError("Unexpected checkpoint")
    if step in M.cycles(start):
        return step, next(d for d in A.ROUTES if d != C.FIRST[seed])
    return step + M.BLOCK, C.FIRST[seed]


def adapter(out, run, step, route):
    start, rule, seed = M.spec(run)
    if route not in A.ROUTES or step not in M.checkpoints(start):
        raise ValueError("Unexpected path or checkpoint")
    folder = out / run
    info = json.loads((folder / "info.json").read_text())
    config = dict(env=F.env("discs"), court=F.env("court"), model=F.MODEL,
                  online=dict(steps=M.cycles(start)[-1], batch=8, watch=1))
    expected = dict(start=start, rule=rule, seed=seed, first=C.FIRST[seed], block=M.BLOCK,
                    mask_sha256=F.MASK_HASH, kind="latent", views=list(A.ROUTES), config=config)
    np.testing.assert_equal({k: info.get(k) for k in expected}, expected, err_msg=run)
    model = E.L.Latent(folder / route, step, device="cpu")
    np.testing.assert_equal(model.model.cfg, F.MODEL, err_msg=run)
    F.check_route(out, folder / route / f"ckpt_{step:08d}.pt", model.model, route)
    return model


def digests(out, run, step):
    return [hashlib.sha256((out / run / r / f"ckpt_{step:08d}.pt").read_bytes()).hexdigest()
            for r in A.ROUTES]


def record(out, run, step, domain, name, fingerprints, weights):
    start, rule, seed = M.spec(run)
    cycle, last = phase(run, step)
    if domain not in E.DOMAINS or name not in E.EXAMS:
        raise ValueError("Expected an open exam")
    path = out / "exams" / domain / name / f"{run}_{step}"
    meta = dict(run=run, start=start, rule=rule, training_seed=seed, cycle=cycle, last=last,
                step=step, domain=domain, exam=name, seed=E.EXAMS[name], frames=fingerprints[domain][name],
                mask_sha256=F.MASK_HASH, routes=list(A.ROUTES), weights=weights, starts=256,
                context=A.CONTEXT, recent=A.RECENT, select_batch=A.BATCH, ticks=list(C.TICKS), batch=E.BATCH)
    return path, meta


def classify(models, exam, domain, rule):
    """Apply vm-00200 to the 32 frames ending at s. Known still records both errors."""
    e, s = exam.regular()
    if rule not in ("Auto", "Known", *M.ENERGY_RULES) or domain not in E.DOMAINS or s.min() < A.WIDTH-1:
        raise ValueError("Invalid selector, world or history")
    pair = [models[r].model for r in A.ROUTES]
    choice = np.empty(len(e), np.int8)
    error = np.empty((len(e), 2), np.int64)
    for i in range(0, len(e), A.BATCH):
        part = slice(i, i + A.BATCH)
        past = exam.frames[e[part, None], s[part, None] + np.arange(1-A.WIDTH, 1)]
        selected, squared = A.select(pair, torch.from_numpy(past))
        choice[part], error[part] = selected.numpy(), squared.numpy()
    if rule == "Known":
        choice.fill(A.ROUTES.index(domain))
    return choice, error


def held(raw, domain):
    metrics = C.measure(raw, domain)
    return {kind: metrics[kind] for kind in E.KINDS[domain]}


def load(out, run, step, domain, name, fingerprints, weights=None):
    """Check the selected path and all saved objects and horizons against the two originals."""
    if weights is None:
        weights = digests(out, run, step)
    path, meta = record(out, run, step, domain, name, fingerprints, weights)
    if not E.complete(path, meta):
        raise ValueError(f"Missing or damaged forecast at {path}")
    with np.load(path.with_suffix(".npz")) as data:
        choice, error = data["choice"], data["error"]
        raw = {r: {k.removeprefix(r+"_"): data[k] for k in data if k.startswith(r+"_")}
               for r in (*A.ROUTES, "selected")}
    if (choice.dtype != np.int8 or choice.shape != (meta["starts"],)
            or error.dtype != np.int64 or error.shape != (len(choice), 2)
            or np.any(error < 0) or np.any(error > A.RECENT*64**2*255**2)):
        raise ValueError(f"Invalid selection arrays at {path}")
    expected = error.argmin(1) if meta["rule"] != "Known" else np.full_like(choice, A.ROUTES.index(domain))
    np.testing.assert_array_equal(choice, expected, err_msg=str(path))
    selected = raw["selected"]
    P.match(selected, P.automatic(raw, choice), path)
    e, s, _ = A.indices(domain, A.ANCHOR)
    kinds = np.repeat(E.KINDS[domain], 2 if domain == "discs" else 1)
    for key, value in dict(e=e, s=s, ticks=C.TICKS, kinds=kinds).items():
        np.testing.assert_array_equal(selected[key], value, err_msg=str(path))
    visible = np.isfinite(selected["dist"])
    for r in A.ROUTES:
        np.testing.assert_array_equal(np.isfinite(raw[r]["dist"]), visible, err_msg=str(path))
        if domain == "discs":
            np.testing.assert_array_equal(np.isfinite(raw[r]["cdist"]), visible, err_msg=str(path))
    saved = json.loads(path.with_suffix(".json").read_text())
    np.testing.assert_equal(held(selected, domain), saved["held"], err_msg=str(path))
    return raw, choice, error


def evaluate(out, run, fingerprints, follow=False):
    start, rule, _ = M.spec(run)
    exams = {}
    for step in M.checkpoints(start):
        if follow:
            for route in A.ROUTES:
                F.wait_for_checkpoint(out / run, route, step)
        weights = digests(out, run, step)
        jobs = [record(out, run, step, d, name, fingerprints, weights)
                for d, name in product(A.ROUTES, E.EXAMS)]
        todo = [(path, meta) for path, meta in jobs if not E.complete(path, meta)]
        if not todo:
            continue
        with ExitStack() as stack:
            pair = {r: stack.enter_context(closing(adapter(out, run, step, r))) for r in A.ROUTES}
            for path, meta in todo:
                d, name = meta["domain"], meta["exam"]
                if (d, name) not in exams:
                    exam = E.exam_for(F.env(d), name)
                    if E.fingerprint(exam) != meta["frames"] or len(exam.regular()[0]) != meta["starts"]:
                        raise ValueError(f"Unexpected recording for {d} {name}")
                    exams[d, name] = exam
                exam = exams[d, name]
                choice, error = classify(pair, exam, d, rule)
                raw = {r: C.score(pair[r], exam) for r in A.ROUTES}
                raw["selected"] = P.automatic(raw, choice)
                arrays = {f"{r}_{key}": v for r, a in raw.items() for key, v in a.items()}
                E.save(path, dict(arrays, choice=choice, error=error), dict(meta, held=held(raw["selected"], d)))
                load(out, run, step, d, name, fingerprints, weights)
                print(run, step, d, name, flush=True)


def means(rows):
    """Equal weights across recordings and cycles. A missing area makes its mean undefined."""
    result = {}
    for key in rows[0]:
        values = np.asarray([row[key] for row in rows], float)
        if np.isinf(values).any() or (key != "area" and np.isnan(values).any()):
            raise ValueError(f"Invalid {key} scores")
        result[key] = [None if np.isnan(x) else float(x) for x in values.mean(0)]
    return result


def accuracy(rows, domain):
    """Recover exact per-recording hit fractions for the inclusive +16 thresholds."""
    i = C.TICKS.index(16)
    field = E.KINDS[domain][0]
    total = Fraction()
    for row in rows:
        n = int(row["n"][i])
        hits = n * row[field][i]
        if n <= 0 or abs(hits - round(hits)) > 1e-10:
            raise ValueError("Missing or inconsistent target counts")
        total += Fraction(round(hits), n)
    return total / len(rows)


def decision(start, seed, last, domain, auto, known, previous):
    margin = Fraction(3, 100)
    passed = auto >= known - margin
    floor = None
    if start == "Warm":
        passed &= auto >= previous - margin
    else:
        floor = Fraction(1, 5 if domain == "court" else 10)
        passed &= auto >= floor
    return dict(start=start, seed=seed, last=last, domain=domain, auto=float(auto), known=float(known),
                delta=float(auto-known), previous=None if previous is None else float(previous),
                vs_previous=None if previous is None else float(auto-previous),
                floor=None if floor is None else float(floor), passed=passed)


def baseline(previous, fingerprints, available):
    """vm-00199's actual 240k checkpoint anchors both phases of each Warm life."""
    reference = {}
    for seed, domain in product(C.FIRST, A.ROUTES):
        last = next(d for d in A.ROUTES if d != C.FIRST[seed])
        records = F.records(previous, "Routed", seed, A.STEP, last, domain, fingerprints)
        reference[seed, domain] = [F.read_record(path, meta, available) for path, meta in records]
    old = {str(seed): {d: means(reference[seed, d]) for d in A.ROUTES} for seed in C.FIRST}
    return old, {k: accuracy(rows, k[1]) for k, rows in reference.items()}


def prior(previous, fingerprints):
    return baseline(previous, fingerprints, {})[0]


def collect(out, previous, fingerprints):
    available = {}
    old, reference = baseline(previous, fingerprints, available)
    scores, phases, rates = {}, {}, {}
    for run in M.RUNS:
        start, rule, seed = M.spec(run)
        scores[run], phases[run] = {}, {}
        groups = {(last, d): [] for last, d in product(A.ROUTES, repeat=2)}
        for step in M.checkpoints(start):
            _, last = phase(run, step)
            weights = digests(out, run, step)
            scores[run][str(step)] = {}
            for d in A.ROUTES:
                rows = []
                for name in E.EXAMS:
                    raw, choice, error = load(out, run, step, d, name, fingerprints, weights)
                    a = raw["selected"]
                    np.testing.assert_array_equal(np.isfinite(a["dist"]), available[d, name])
                    row = C.measure(a, d)
                    row["a"] = [(choice == 0).mean()] * len(C.TICKS)
                    row["ties"] = [(error[:, 0] == error[:, 1]).mean()] * len(C.TICKS)
                    rows.append(row)
                scores[run][str(step)][d] = means(rows)
                groups[last, d].extend(rows)
        for (last, d), rows in groups.items():
            phases[run].setdefault(last, {})[d] = means(rows)
            rates[start, rule, seed, last, d] = accuracy(rows, d)

    decisions = []
    for start, seed, last, d in product(M.CYCLES, C.FIRST, A.ROUTES, A.ROUTES):
        auto, known = [rates[start, rule, seed, last, d] for rule in ("Auto", "Known")]
        before = reference[seed, d] if start == "Warm" else None
        decisions.append(decision(start, seed, last, d, auto, known, before))
    skill = {s: all(r["passed"] for r in decisions if r["start"] == s) for s in M.CYCLES}
    return dict(ticks=list(C.TICKS), scores=scores, phases=phases, previous=old, decisions=decisions, skill=skill)


def report(result):
    print("# Forecasts after learning with two paths\n")
    print("Each recording and sampled cycle has equal weight. Values are fractions. "
          "Last is the most recently visited world. The Cold floor applies to Auto.\n")
    table("Skill at +16", ["Start", "Seed", "Last", "World", "Auto", "Known", "Auto − Known",
                           "240k", "Auto − 240k", "Floor", "Pass"],
          [[v if v is not None else "—" for v in row.values()] for row in result["decisions"]])
    for domain in A.ROUTES:
        field = E.KINDS[domain][0]
        keys = ["lost", "a", "ties"] + (["centre", "area"] if domain == "discs" else [])
        rows = []
        for run, steps in result["scores"].items():
            for tick, data in steps.items():
                v = data[domain]
                rows.append([run, tick, phase(run, int(tick))[1], *v[field],
                             *(v[k][1] if v[k][1] is not None else "—" for k in keys)])
        table(f"{field.title()} accuracy and +16 checks", ["Run", "Tick", "Last", "+8", "+16", "+32", *keys], rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "mixed", "previous"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", choices=(*M.RUNS, *M.ENERGY_SPECS, *M.LONG_SPECS))
    mode.add_argument("--summary", action="store_true")
    args = parser.parse_args(argv)
    if args.summary and args.follow:
        parser.error("--follow requires --run")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    fingerprints = F.marks(args.mixed)
    if args.summary:
        result = collect(args.out, args.previous, fingerprints)
        (args.out / "skills.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        report(result)
    else:
        evaluate(args.out, args.run, fingerprints, args.follow)


if __name__ == "__main__":
    main()
