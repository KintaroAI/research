"""Task 00204. Integer thresholds, extension conditions and synthetic archived readings."""
import json

import numpy as np
import pytest

pytest.importorskip("torch")
import consolidation_check as C
from forecast_eval import save


def test_exact_paired_rule_and_fixed_switch():
    n = np.full((4, 2, 5), 200)
    switch = np.full((4, 2, 1), .25)
    after = np.full(n.shape, .25)
    after[:3, :, -1] = .40  # Exactly three points when averaged over five saves.
    row = C.compare(after, switch, n)
    assert row["verdict"] == row["endpoint"] == "ahead"
    assert row["omissions"] == ["ahead"] * 4 + ["unresolved"]
    after[2, 1, -1] = .25
    after[3, 1, -1] = .40  # Three recordings on each seed but only two in common.
    assert C.compare(after, switch, n)["endpoint"] == "unresolved"
    after[:] = .22
    assert C.compare(after, switch, n)["endpoint"] == "behind"


def test_extension_needs_all_conditions_in_one_order():
    endpoints = {}
    for first, old, new in (("Court", "court", "discs"), ("Discs", "discs", "court")):
        for arm in ("Decay", "Constant", "Slow"):
            endpoints[first, old, arm, "Ordinary"] = "ahead"
            endpoints[first, new, arm, "Ordinary"] = "unresolved"
            endpoints[first, new, arm, "Before"] = "ahead"
    assert C.extension(endpoints)["extend"] == ["Decay", "Constant"]
    endpoints["Court", "discs", "Decay", "Before"] = "unresolved"
    endpoints["Discs", "court", "Decay", "Ordinary"] = "behind"
    endpoints["Court", "court", "Constant", "Ordinary"] = "unresolved"
    assert C.extension(endpoints) == dict(Court=dict(Decay=False, Constant=False),
                                          Discs=dict(Decay=False, Constant=True), extend=["Constant"])


def raw(domain, hits):
    kinds = np.array(C.KINDS[domain])
    dist = np.full((len(kinds), 256, 5), 3.)
    dist[0, :hits, 1] = 2.
    if domain == "court":
        dist[0, 200:] = np.nan
    found = np.isfinite(dist)
    # A prediction at the exact target location still misses if detection failed.
    dist[:, 199] = 0.
    found[:, 199] = False
    a = dict(e=np.repeat(np.arange(16), 16), s=np.tile(C.W.STARTS, 16), kinds=kinds,
             dist=dist, found=found, ticks=C.HORIZONS, sq=np.full((256, 5), 4 * 4096))
    if domain == "discs":
        a.update(cdist=dist + 1, cfound=found)
    return a


def test_recount_unavailable_missing_and_secondary():
    a = raw("court", 6)
    available = np.isfinite(a["dist"])
    row = C.measure(a, available)
    np.testing.assert_array_equal(row["n"], [200] * 5)
    np.testing.assert_array_equal(row["ball"], [0, .03, 0, 0, 0])
    np.testing.assert_array_equal(row["lost"], [1 / 200] * 5)
    np.testing.assert_array_equal(row["second_lost"], [1 / 256] * 5)
    np.testing.assert_array_equal(row["rmse"], [2.] * 5)
    a["found"][0, 200, 0] = True
    with pytest.raises(ValueError, match="detection"):
        C.measure(a, available)
    a["dist"][0, 200, 0] = 0.
    with pytest.raises(AssertionError):
        C.measure(a, available)
    b = raw("discs", 16)
    row = C.measure(b, np.isfinite(b["dist"]))
    assert row["food"][1] == 16 / 512 and row["centre"][1] == 0


def test_recount_matches_producer_and_rejects_corruption(tmp_path, monkeypatch):
    import consolidation_eval as E

    mixed = tmp_path / "reference"
    out = tmp_path / "pilot"
    for domain in C.KINDS:
        for exam, seed in C.EXAMS.items():
            base = mixed / "exams" / domain / exam / "Mixed_s1_140000"
            meta = dict(domain=domain, life="Mixed_s1", run="Mixed_s1", step=140000,
                        global_step=140000, exposure=70000, exam=exam, seed=seed,
                        training_seed=1, starts=256, ticks=C.HORIZONS, batch=64, frames=f"{domain}-{seed}")
            save(base, raw(domain, 0), meta)
    marks = E.marks(mixed)
    for first in C.ORDERS:
        for domain, kinds in C.KINDS.items():
            old = first.lower() == domain
            for arm in C.ARMS:
                for step in E.steps(arm):
                    # Only Decay improves the old target at +16 at 20k, with a five-save mean below threshold.
                    if arm == "Before":
                        hits = 150 if old else 0
                    elif old:
                        hits = 20 if arm == "Decay" and step == 20000 else 0
                    else:
                        hits = 60
                    a = raw(domain, hits)
                    held = {kind: [0.] * 5 for kind in kinds}
                    held[kinds[0]][1] = hits / (200 if domain == "court" else 512)
                    for seed in (1, 2):
                        for path, meta in E.records(out, first, domain, arm, seed, step, marks):
                            save(path, a, dict(meta, held=held))
    data = E.collect(out, marks)
    np.savez_compressed(out / "worlds.npz", **data)
    report = E.decisions(data)
    assert report["extension"]["extend"] == ["Decay"]
    decisions = out / "decisions.json"
    decisions.write_text(json.dumps(report))
    C.recount(out, mixed)
    # Reusing an intact marker with a substituted NPZ must fail before computing any summary.
    (out / "exams/court/work/Court_Ordinary_s1_2000.npz").write_bytes(b"broken")
    with pytest.raises(AssertionError):
        C.readings(out, mixed)
    report["extension"]["extend"] = []
    decisions.write_text(json.dumps(report))
    monkeypatch.setattr(C, "readings", lambda *_: data)
    with pytest.raises(AssertionError):
        C.recount(out, mixed)
