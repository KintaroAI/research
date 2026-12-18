"""Task 00207. Cross-check the summary with synthetic detector records and no inference."""
from itertools import product
import json

import numpy as np
import pytest

import cadence_recount as R


def test_steps_exposures_and_distinct_labels():
    records = list(R.series("discs"))
    assert len(records) == len({label for label, *_ in records}) == 264
    meta = {label: info for label, info, *_ in records}
    for arm, first, second in (("Tick", 79999, 159999), ("Short", 78000, 158000),
                               ("Long", 60000, 140000), ("Balance", 78000, 158000)):
        court_first = meta[f"{arm}_s1_Live_{second}"]
        discs_first = meta[f"{arm}_s2_Live_{second}"]
        assert (court_first["last"], court_first["exposure"]) == ("court", first)
        assert (discs_first["last"], discs_first["exposure"]) == ("discs", 80000)
        assert meta[f"{arm}_s1_Live_160000"]["last"] == "discs"
        assert meta[f"{arm}_s2_Live_160000"]["last"] == "court"
    assert len(set(R.pairs())) == 24


def raw(domain, hits=0, reference=False):
    ticks = [*R.TICKS, 64, 100] if reference else R.TICKS
    kinds = np.array(R.KINDS[domain])
    dist = np.full((len(kinds), 256, len(ticks)), 3.)
    if domain == "court":
        dist[0, 200:] = np.nan
    dist[0, :hits, 1] = 2.
    # Even a zero distance is a miss when the detector did not find the target.
    found = np.isfinite(dist)
    dist[:, 199] = 0.
    found[:, 199] = False
    data = dict(e=R.COPIES, s=R.STARTS, ticks=ticks, kinds=kinds, dist=dist, found=found,
                sq=np.full((256, len(ticks)), 9*4096.))
    if domain == "discs":
        data.update(cdist=dist+1., cfound=found.copy())
        if not reference:
            data.update(area=np.ones_like(dist))
            data["cfound"][:2, :, 2] = False
    return data


def test_hits_eligibility_median_and_missing():
    a = raw("court", 6)
    mask = np.isfinite(a["dist"])
    row, hits = R.measure(a, mask)
    np.testing.assert_equal(hits["ball"], [0, 6, 0])
    np.testing.assert_equal(row["ball"], [0, .03, 0])
    np.testing.assert_equal(row["lost"], 1/200)
    np.testing.assert_equal(row["second_lost"], 1/256)
    np.testing.assert_equal(row["rmse"], 3.)
    a["found"][0, 200, 0] = True
    with pytest.raises(ValueError, match="unavailable"):
        R.measure(a, mask)
    a["found"][0, 200, 0] = False
    a["dist"][0, [199, 200], 0] = [np.nan, 0.]
    with pytest.raises(AssertionError, match="eligible"):
        R.measure(a, mask)
    b = raw("discs", 16)
    b["cfound"][:2, :, 1] = False
    b["cfound"][0, :4, 1] = True
    b["area"][0, :4, 1] = [.2, 1., 2., 12.]
    row, hits = R.measure(b, np.isfinite(b["dist"]))
    assert row["food"][1] == 16/512 and row["centre"][1] == hits["centre"][1] == 0
    assert row["area"][1] == 1.5 and np.isnan(row["area"][2])


def test_threshold_same_recordings_and_omission_order():
    n = np.broadcast_to(np.array([100, 200, 100, 200])[:, None, None], (4, 2, 3))
    gap = np.zeros_like(n)
    gap[:3, 0, 1] = [9, 18, 9]
    gap[1:, 1, 1] = [18, 9, 18]
    result = R.compare(gap, n)
    assert result["verdict"] == "unresolved"  # Three for each seed but only two in common.
    gap[0, 1, 1] = 9
    result = R.compare(gap, n)
    assert result["verdict"] == "ahead" and result["endpoint"] == "unresolved"
    assert result["omissions"] == ["ahead", "unresolved", "ahead"]
    np.testing.assert_allclose(result["mean"], [.0225, .03])
    assert R.compare(-gap, n)["verdict"] == "behind"


def synthetic_archive(out, mixed):
    import cadence_eval as C

    for d, (name, seed) in product(C.E.DOMAINS, C.E.EXAMS.items()):
        path = mixed / "exams" / d / name / "Mixed_s1_140000"
        meta = dict(domain=d, exam=name, seed=seed, batch=64, starts=256, ticks=C.E.TICKS,
                    life="Mixed_s1", run="Mixed_s1", training_seed=1, step=140000, global_step=140000,
                    exposure=70000, frames=f"{d}-{name}")
        C.E.save(path, raw(d, reference=True), meta)
    marks = C.marks(mixed)
    for arm, d, seed in product(C.ARMS, C.E.DOMAINS, (1, 2)):
        for view, (cycle, last, step) in product(C.views(arm), C.snapshots(arm, seed)):
            hits = 40
            if last == "discs" and d == "court":
                if arm == "Short" and view in ("H1000", "H20000", "Reward"):
                    hits = 46  # Three points at each cycle.
                if arm == "Long" and view == "H1000" and cycle == 240000:
                    hits = 52  # Endpoint lead only.
            if last == d == "court" and arm == "Short" and view == "H20000":
                hits = 34  # A deficit disqualifies this otherwise useful copy.
            a = raw(d, hits)
            held = {kind: [0.]*3 for kind in C.E.KINDS[d]}
            held[C.E.KINDS[d][0]][1] = hits / (200 if d == "court" else 512)
            for path, expected in C.records(out, arm, seed, view, cycle, last, d, marks):
                assert expected["step"] == step
                C.E.save(path, a, dict(expected, held=held))
    data = C.collect(out, marks)
    report = dict(C.decisions(data), scores=C.scores(data))
    np.savez_compressed(out / "worlds.npz", **data)
    (out / "decisions.json").write_text(json.dumps(report, allow_nan=False))
    return report


def test_recount_all_records_and_reject_damage(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    out, mixed = tmp_path / "out", tmp_path / "mixed"
    report = synthetic_archive(out, mixed)
    assert report["reward"] and report["retention"]["Short"]["H1000"]
    assert not report["retention"]["Long"]["H1000"]
    assert not report["retention"]["Short"]["H20000"]
    assert report["scores"]["Tick_Live_court_discs_area"]["mean"][0][2] is None
    saved = R.readings(out, mixed)
    monkeypatch.setattr(R, "readings", lambda *_: saved)
    R.recount(out, mixed)
    report["comparisons"]["Short Reward minus Short H7000 after discs court ball +16"]["omissions"][1] = "behind"
    with pytest.raises(ValueError, match="omissions"):
        R.verify_decisions(report, *saved)
    label = out / "exams/discs/work/Long_s1_Live_140000"
    marker = json.loads(label.with_suffix(".json").read_text())
    with pytest.raises(ValueError, match="exposure"):
        R.record(label, dict(marker, exposure=80000))
    label.with_suffix(".npz").write_bytes(b"wrong record")
    with pytest.raises(ValueError, match="digest"):
        R.record(label, marker)
