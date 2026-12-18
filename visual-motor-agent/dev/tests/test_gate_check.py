"""Task 00205. Independent choice, selection and endpoint checks on synthetic archives."""
from itertools import product
import json

import numpy as np
import pytest

pytest.importorskip("torch")
from consolidation_check import KINDS
import consolidation_eval as A
from forecast_eval import save
import gate
import gate_check as C
import gate_eval as E


def starts():
    return dict(e=np.repeat(np.arange(16), 16), s=np.tile(A.E.W.STARTS, 16))


def test_integer_error_bounds_and_ties():
    peak = 8 * 64**2 * 255**2
    a = dict(starts(), slow_sq=np.tile(np.array([peak, 0], np.int64), 128),
             combined_sq=np.full(256, peak, np.int64), fast=np.arange(256) % 2 == 0)
    assert C.choices(a).sum() == 128
    with pytest.raises(AssertionError):
        C.choices(dict(a, fast=np.zeros(256, bool)))
    for err in (np.full(256, -1), np.full(256, peak + 1), np.full(256, np.nan), np.zeros(255, np.int64)):
        with pytest.raises(ValueError, match="combined_sq"):
            C.choices(dict(a, combined_sq=err))


def raw(domain, hits=slice(0)):
    kinds = np.array(KINDS[domain])
    dist = np.full((len(kinds), 256, 5), 4.)
    dist[0, hits, 1] = 2.
    if domain == "court":
        dist[0, 200:] = np.nan
    a = dict(starts(), kinds=kinds, ticks=A.E.TICKS, dist=dist, found=np.isfinite(dist),
             sq=np.full((256, 5), 4096.))
    if domain == "discs":
        a.update(cdist=dist + 1, cfound=a["found"].copy())
    return a


def test_one_choice_per_start_for_all_measurements():
    fast = np.arange(256) % 2 == 0
    for domain in ("court", "discs"):
        slow, combined = raw(domain), raw(domain)
        available = np.isfinite(slow["dist"])
        # Both models locate every object at +8, but only on rows where they were *not* chosen.
        for a, take in ((slow, ~fast), (combined, fast)):
            a["dist"][:, ~take, 0] = np.where(available[:, ~take, 0], 0., np.nan)
            a["found"][:, take, 2] = False
            if domain == "discs":
                a["cdist"][:, take, 3] = 1.
        combined["sq"][:] = 9 * 4096
        row = C.selected(slow, combined, fast, available)
        for kind in slow["kinds"]:
            assert row[kind][0] == 0
        assert row["lost"][2] == row["second_lost"][2] == 1
        np.testing.assert_allclose(row["rmse"], np.sqrt(5))
        if domain == "discs":
            assert row["centre"][3] == 1
        else:
            np.testing.assert_array_equal(row["n"], [200] * 5)


@pytest.mark.parametrize("domain,ref,result,test", [
    ("court", "Combined", "unresolved", "routing"),
    ("discs", "Slow", "unresolved", "routing"),
    ("court", "Slow", "behind", "routing"),
    ("discs", "Combined", "behind", "routing"),
    ("court", "Ordinary", "unresolved", "ordinary"),
    ("discs", "Ordinary", "behind", "ordinary"),
])
def test_independent_decisions(domain, ref, result, test):
    rows = {}
    for order, arm, d in product(A.ORDERS, A.SPLIT, A.E.DOMAINS):
        old = order.lower() == d
        rows[order, arm, d] = dict(Slow="unresolved" if old else "ahead",
                                   Combined="ahead" if old else "unresolved",
                                   Ordinary="ahead" if old else "unresolved")
    rows["Court", "Decay", domain][ref] = result
    for name, values in C.conclusions(rows).items():
        for first, arm in product(A.ORDERS, A.SPLIT):
            assert values[first][arm] == ((name, first, arm) != (test, "Court", "Decay"))


def test_synthetic_archive_recount(tmp_path):
    mixed, previous, out = (tmp_path / name for name in ("mixed", "previous", "out"))
    for d, (exam, seed) in product(A.E.DOMAINS, A.E.EXAMS.items()):
        meta = dict(domain=d, life="Mixed_s1", run="Mixed_s1", step=140000, global_step=140000,
                    exposure=70000, exam=exam, seed=seed, training_seed=1, starts=256,
                    ticks=A.E.TICKS, batch=64, frames=f"{d}-{seed}")
        save(mixed / "exams" / d / exam / "Mixed_s1_140000", raw(d), meta)
    marks = A.marks(mixed)
    index = np.arange(256)
    fast = (index < 100) | (index >= 200)  # Includes the 56 inactive ball starts.
    choice = dict(starts(), slow_sq=np.ones(256, np.int64), combined_sq=np.where(fast, 0, 2), fast=fast)
    for first, d, seed, arm in product(A.ORDERS, A.E.DOMAINS, (1, 2), A.ARMS):
        old = first.lower() == d
        for step in A.steps(arm):
            if arm in A.SPLIT:
                for path, meta in gate.records(out, first, d, arm, seed, step, marks):
                    save(path, choice, meta)
            if arm in ("Before", "Slow"):
                hits = slice(100, 180 if arm == "Before" else 125) if old else slice(0)
            else:
                hits = slice(0) if old else slice(180 if arm == "Ordinary" else 80)
            a = raw(d, hits)
            values = A.E.measure(a, d)
            held = {key: values[key] for key in A.E.KINDS[d]}
            for path, meta in A.records(previous, first, d, arm, seed, step, marks):
                save(path, a, dict(meta, held=held))
    data = E.collect(out, previous, marks)
    np.testing.assert_array_equal(data["Court_court_Decay_Gate_fast"], 156 / 256)
    assert np.all(data["Court_court_Decay_Gate_ball"][..., 1] == 80 / 200)
    assert np.all(data["Court_court_Constant_Gate_ball"][..., 1] == 25 / 200)
    report = E.decisions(data)
    assert report["routing"]["Discs"]["Decay"] and not report["ordinary"]["Discs"]["Decay"]
    np.savez_compressed(out / "worlds.npz", **data)
    (out / "decisions.json").write_text(json.dumps(report))
    C.recount(out, previous, mixed)
    report["comparisons"]["Court court Decay Gate minus Slow ball +16"]["omissions"][0] = "ahead"
    with pytest.raises(AssertionError):
        C.verify(data, report)
    marker = out / "choices/court/work/Court_Decay_s1_2000.json"
    original = marker.read_text()
    marker.write_text(json.dumps(dict(json.loads(original), context=23)))
    with pytest.raises(AssertionError):
        C.readings(out, previous, mixed)
    marker.write_text(original)
    (previous / "exams/court/work/Court_Before_s1_0.npz").write_bytes(b"broken")
    with pytest.raises(AssertionError):
        C.readings(out, previous, mixed)
