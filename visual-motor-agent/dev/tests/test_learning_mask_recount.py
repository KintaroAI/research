"""Task 00216. Recount synthetic runs and exercise the exact thresholds."""
from fractions import Fraction
from itertools import product
import json

import numpy as np
import pytest

import learning_mask_recount as V
from test_cadence_recount import raw


def test_permutation_mixed_windows_and_monopoly_boundaries():
    world = np.repeat([0, 1], 25)[:, None].repeat(8, axis=1)
    pure = np.ones_like(world, dtype=bool)
    pure[20:25] = False
    choice = world.copy()
    choice[~pure] = 1
    choice[0, 0] = 1
    # Exactly 19/20 on pure newest observations for the first world.
    assert V.specialization(choice, world, pure, "Warm") == (True, False)
    assert V.specialization(1-choice, world, pure, "Warm") == (False, False)
    assert V.specialization(1-choice, world, pure, "Cold") == (True, False)
    choice[:, 1:] ^= 1  # Replay and newest cannot use opposite permutations.
    assert V.specialization(choice, world, pure, "Cold") == (False, False)
    choice.fill(0)
    choice[20, :4] = 1
    assert V.specialization(choice, world, pure, "Cold") == (False, True)
    choice[20, 4] = 1  # Mixed assignments count toward the monopoly test.
    assert V.specialization(choice, world, pure, "Cold") == (False, False)


def test_equal_recording_weights_and_ties():
    results = [({"n": [10], "ball": [.1]}, Fraction(1, 10)), ({"n": [20], "ball": [.3]}, Fraction(6, 20))]
    assert V.verify_mean({"n": [15], "ball": [.2]}, results, "court") == Fraction(1, 5)
    choice = np.ones(2, np.int8)
    errors = np.zeros((2, 2), np.int64)
    V.assignments(choice, errors, "Known", choice, "world B")
    with pytest.raises(AssertionError, match="Wrong assignment"):
        V.assignments(choice, errors, "Auto", choice, "world B")


def synthetic(folder):
    pytest.importorskip("torch")
    import learning_mask_check as C
    import learning_mask_eval as M

    out, mixed, prev = [folder / name for name in ("out", "mixed", "previous")]
    for d, (name, seed) in product(V.DOMAINS, V.EXAMS.items()):
        path = mixed / "exams" / d / name / "Mixed_s1_140000"
        meta = dict(domain=d, exam=name, seed=seed, batch=64, starts=256, ticks=M.E.TICKS,
                    life="Mixed_s1", run="Mixed_s1", training_seed=1, step=140000, global_step=140000,
                    exposure=70000, frames=f"{d}-{name}")
        M.E.save(path, raw(d, reference=True), meta)
    marks = M.F.marks(mixed)
    for seed, d in product(V.SEEDS, V.DOMAINS):
        last = V.DOMAINS[2-seed]
        data = raw(d, hits=46 if d == "court" else 52)
        for path, meta in M.F.records(prev, "Routed", seed, 240000, last, d, marks):
            M.E.save(path, data, dict(meta, held=M.held(data, d)))

    runs = {}
    for run, (start, rule, seed) in V.RUNS.items():
        (out / run).mkdir(parents=True)
        n = V.STEPS[start][-1] - 31
        origins = np.minimum(np.arange(n)[:, None], [n, 0, 2000, 1970, 0, 2000, 0, 2000])
        world = M.M.labels(seed, origins)
        route = world.copy()
        if rule == "Auto":
            if start == "Warm":
                route[:-12000] = 0
            elif seed == 1:
                route ^= 1
            else:
                route.fill(1)
        errors = np.stack((route, 1-route), axis=-1).astype(np.int64)
        np.savez(out / run / "events.npz", starts=origins, choice=route, error=errors)
        runs[run] = C.summarize(start, route, errors, origins, world)
        for step in V.STEPS[start]:
            for d in V.DOMAINS:
                p = out / run / d / f"ckpt_{step:08d}.pt"
                p.parent.mkdir(exist_ok=True)
                p.write_text(str(p))
            weights = M.digests(out, run, step)
            for d in V.DOMAINS:
                # Warm exactly matches the three-point limit on ball. Cold
                # seed 2 misses the floor despite matching its control.
                hits = 52 if d == "discs" else 40 - int(start == "Cold" and seed == 2)
                pair = {r: raw(d, hits=hits) for r in V.DOMAINS}
                pair["discs"]["sq"] += 4096
                error = np.zeros((256, 2), np.int64)
                error[1::2, 0] = 1
                choice = error.argmin(1).astype(np.int8)
                if rule == "Known":
                    choice.fill(V.DOMAINS.index(d))
                pair["selected"] = M.P.automatic(pair, choice)
                data = {f"{r}_{k}": v for r, row in pair.items() for k, v in row.items()}
                for name in V.EXAMS:
                    path, meta = M.record(out, run, step, d, name, marks, weights)
                    M.E.save(path, dict(data, choice=choice, error=error),
                             dict(meta, held=M.held(pair["selected"], d)))
    events = dict(runs=runs, specialization=dict(Warm=True, Cold=False))
    (out / "events.json").write_text(json.dumps(events))
    (out / "skills.json").write_text(json.dumps(M.collect(out, prev, marks), allow_nan=False))
    return out, mixed, prev


def test_recount_decisions_and_detect_corruption(tmp_path, capsys):
    out, mixed, prev = synthetic(tmp_path)
    V.recount(out, mixed, prev)
    lines = capsys.readouterr().out
    assert "Warm specialization=True skill=True qualifies=True" in lines
    assert "Cold specialization=False skill=False qualifies=False" in lines
    events = json.loads((out / "events.json").read_text())
    events["runs"]["ColdAuto_s2"]["monopoly"] = False
    (out / "events.json").write_text(json.dumps(events))
    with pytest.raises(ValueError, match="monopoly"):
        V.events(out)
    events["runs"]["ColdAuto_s2"]["monopoly"] = True
    events["runs"]["WarmAuto_s1"]["visits"][0]["replay_a"] -= 1
    (out / "events.json").write_text(json.dumps(events))
    with pytest.raises(ValueError, match="visit"):
        V.events(out)

    import learning_mask_eval as M

    # Rewrite the digest as well. This changes no detector hit count.
    path = out / "exams/discs/work/WarmAuto_s2_16000"
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz")) as data:
        raw_data = dict(data)
    raw_data["selected_sq"][0, 2] += 1
    M.E.save(path, raw_data, meta)
    with pytest.raises(AssertionError, match="automatic sq"):
        V.forecast(path, {"domain": "discs", "rule": "Auto"}, np.isfinite(raw_data["selected_dist"]))
