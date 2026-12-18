"""Task 00206. A synthetic switch and two gates with different per-start choices."""
from itertools import product
import json

import numpy as np
import pytest

pytest.importorskip("torch")
import consolidation_eval as A
from forecast_eval import save
import gate
import gate_eval
import switch_gate_check as C
from test_gate_check import raw, starts


@pytest.mark.parametrize("old,ref,verdict,test", [
    (True, "Ordinary", "unresolved", "routing"),
    (False, "Frozen", "unresolved", "routing"),
    (True, "Frozen", "behind", "routing"),
    (False, "Ordinary", "behind", "routing"),
    (True, "Decay", "behind", "decay"),
    (False, "Decay", "unresolved", "decay"),
])
def test_decisions_use_both_worlds(old, ref, verdict, test):
    endpoints = {}
    for first, domain in product(A.ORDERS, A.E.DOMAINS):
        if first.lower() == domain:
            row = dict(Ordinary="ahead", Frozen="unresolved", Decay="unresolved")
        else:
            row = dict(Ordinary="unresolved", Frozen="ahead", Decay="ahead")
        endpoints[first, domain] = row
    endpoints["Discs", "discs" if old else "court"][ref] = verdict
    results = C.conclusions(endpoints)
    assert results[test] == {"Discs": False, "Court": True}
    assert all(v for key, by_order in results.items() if key != test for v in by_order.values())


def synthetic(out, previous, mixed, gated):
    for d, (exam, seed) in product(A.E.DOMAINS, A.E.EXAMS.items()):
        meta = dict(domain=d, life="Mixed_s1", run="Mixed_s1", step=140000, global_step=140000,
                    exposure=70000, exam=exam, seed=seed, training_seed=1, starts=256,
                    ticks=A.E.TICKS, batch=64, frames=f"{d}-{seed}")
        save(mixed / "exams" / d / exam / "Mixed_s1_140000", raw(d), meta)
    marks = A.marks(mixed)
    index = np.arange(256)
    for first, d, seed, arm in product(A.ORDERS, A.E.DOMAINS, (1, 2), A.ARMS):
        old = first.lower() == d
        for step in A.steps(arm):
            if arm in (*A.SPLIT, "Ordinary"):
                # All Ordinary choices are ties, including 56 unavailable ball starts.
                use = ((index % 2 == 0) | (index >= 200)) if arm == "Ordinary" else (index < (0 if old else 60))
                choice = dict(starts(), slow_sq=np.ones(256, np.int64),
                              combined_sq=np.where(use, 1, 2), fast=use)
                for path, meta in gate.records(out if arm == "Ordinary" else gated, first, d, arm, seed, step, marks):
                    save(path, choice, meta)
            # Frozen locates old targets on odd starts. Ordinary locates new ones on even starts.
            hits = slice(0)
            if old and arm == "Before":
                hits = slice(1, 200, 2)
            elif not old and arm in ("Decay", "Ordinary"):
                hits = slice(0, 200, 2)
            a = raw(d, hits)
            if arm == "Ordinary":
                a["found"][:, :, 2] = False
                a["sq"][:] *= 9
            values = A.E.measure(a, d)
            held = {key: values[key] for key in A.E.KINDS[d]}
            for path, meta in A.records(previous, first, d, arm, seed, step, marks):
                save(path, a, dict(meta, held=held))
    np.savez_compressed(gated / "worlds.npz", **gate_eval.collect(gated, previous, marks))
    return marks


def test_full_recount(tmp_path):
    import switch_gate_eval as E

    out, previous, mixed, gated = roots = tuple(tmp_path / name for name in ("out", "previous", "mixed", "gated"))
    marks = synthetic(*roots)
    data = E.collect(out, previous, gated, marks)
    report = E.decisions(data)
    np.testing.assert_equal(data["Discs_court_Gate_fast"], 156 / 256)
    np.testing.assert_equal(data["Discs_court_Gate_lost"][..., 2], .5)
    np.testing.assert_equal(data["Discs_court_Gate_second_lost"][..., 2], 156 / 256)
    np.testing.assert_equal(data["Discs_court_Gate_ball"][..., 1], .5)
    np.testing.assert_equal(data["Discs_court_Decay_ball"][..., 1], .15)
    assert all(report["routing"].values()) and all(report["decay"].values())
    np.savez_compressed(out / "worlds.npz", **data)
    (out / "decisions.json").write_text(json.dumps(report))
    C.recount(*roots)

    row = report["comparisons"]["Discs court Gate minus Decay ball +16"]
    row["omissions"][0] = "behind"
    with pytest.raises(AssertionError):
        C.verify(data, report)

    # Alter a frozen error while leaving the flag valid and recomputing the hash.
    base = gated / "choices/court/work/Court_Decay_s1_2000"
    with np.load(base.with_suffix(".npz")) as saved:
        change = dict(saved)
    change["slow_sq"][0] = 0
    save(base, change, json.loads(base.with_suffix(".json").read_text()))
    with pytest.raises(AssertionError, match="Court_Decay_s1_2000"):
        C.readings(*roots)
    (out / "choices/court/work/Court_Ordinary_s1_2000.npz").write_bytes(b"invalid")
    with pytest.raises(AssertionError, match="Court_Ordinary_s1_2000"):
        C.readings(*roots)
