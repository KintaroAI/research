"""Task 00210. Recount synthetic detections with two visit orders and unequal run lengths."""
from itertools import product
import json

import numpy as np
import pytest

import returns_recount as R


def test_checkpoint_exposure_and_pair_coverage():
    for domain in ("court", "discs"):
        checkpoints = list(R.series(domain))
        meta = {label: row for label, row, *_ in checkpoints}
        assert len(checkpoints) == len(meta) == 504
        for arm, b in (("Return", 2000), ("Feedback", 2000), ("B100", 100),
                       ("B250", 250), ("B500", 500), ("B1000", 1000)):
            for seed, first in ((1, "court"), (2, "discs")):
                early = meta[f"{arm}_s{seed}_Live_{160000-b}"]
                full = meta[f"{arm}_s{seed}_Live_160000"]
                assert early["last"] == first and full["last"] != first
                assert early["exposure"] == 80000 - (b if first != domain else 0)
                assert full["exposure"] == 80000
        assert meta["Return_s2_H7000_1000000"]["exposure"] == 500000
        assert all(r["arm"] == "Return" for r in meta.values() if r["cycle"] > 240000)
    assert len(set(R.pairs())) == len(list(R.pairs())) == 74


def detections(domain, ticks, hits):
    from cadence_recount import COPIES, STARTS

    kinds = np.array(R.KINDS[domain])
    dist = np.full((len(kinds), 256, len(ticks)), 3.)
    if domain == "court":
        dist[0, 200:] = np.nan
    dist[0, :hits, 1] = 2.
    found = np.isfinite(dist)
    dist[:, 199] = 0.  # Missing objects must count as misses even at zero distance.
    found[:, 199] = False
    raw = dict(kinds=kinds, dist=dist, found=found, ticks=ticks, e=COPIES, s=STARTS,
               sq=np.full((256, len(ticks)), 9*4096.))
    if domain == "discs":
        raw.update(cdist=dist+1., cfound=found.copy(), area=np.ones_like(dist))
        raw["cfound"][:2, :, 2] = False
    return raw


def synthetic_archive(out, mixed):
    pytest.importorskip("torch")
    import returns_eval as E

    for d, (name, seed) in product(E.E.DOMAINS, E.E.EXAMS.items()):
        path = mixed / "exams" / d / name / "Mixed_s1_140000"
        meta = dict(domain=d, exam=name, seed=seed, batch=64, starts=256, ticks=E.E.TICKS,
                    life="Mixed_s1", run="Mixed_s1", training_seed=1, step=140000, global_step=140000,
                    exposure=70000, frames=f"{d}-{name}")
        E.E.save(path, detections(d, E.E.TICKS, 0), meta)
    marks = E.marks(mixed)
    for arm, d, seed in product(E.BLOCKS, E.E.DOMAINS, (1, 2)):
        for view, (cycle, last, _) in product(E.views(arm), E.snapshots(arm, seed)):
            hits = 40 + seed
            if (arm, view, last, d) == ("Return", "H7000", "discs", "court"):
                # Ignore the middle dip. The first late cycle gives a three-point mean gain.
                hits += {480000: -30, 720000: -30, 920000: 18}.get(cycle, 0)
            if arm == "Feedback" and last == "court":
                if d == "discs":
                    hits += 16
                elif view == "Live":
                    hits -= 6  # This deficit disqualifies Live but leaves H3000 ahead.
            raw = detections(d, E.TICKS, hits)
            held = {kind: [0.]*3 for kind in E.E.KINDS[d]}
            held[E.E.KINDS[d][0]][1] = hits / (200 if d == "court" else 512)
            for path, meta in E.records(out, arm, seed, view, cycle, last, d, marks):
                E.E.save(path, raw, dict(meta, held=held))
    data = E.collect(out, marks)
    report = dict(E.decisions(data), scores=E.scores(data))
    np.savez_compressed(out / "worlds.npz", **data)
    (out / "decisions.json").write_text(json.dumps(report, allow_nan=False))
    return report


def test_recount_and_reject_wrong_windows_outcomes_and_records(tmp_path, monkeypatch, capsys):
    out, mixed = tmp_path / "out", tmp_path / "mixed"
    report = synthetic_archive(out, mixed)
    assert report["persistence"] and not report["feedback"]
    assert report["retention"]["Feedback H3000 early minus Return H3000 early"]
    assert report["scores"]["Feedback_Live_court_discs_area"]["early"][1][2] is None
    key = "Return_H7000_discs_court_lost"
    assert report["scores"][key]["late"][0][1] == 1/200
    saved = R.readings(out, mixed)
    with monkeypatch.context() as m:
        m.setattr(R, "readings", lambda *_: saved)
        R.recount(out, mixed)
    assert "4032 records, 74 pairs, 1332 comparisons and endpoints, 3996 omissions" in capsys.readouterr().out

    row = report["comparisons"][R.PERSISTENCE + " after discs court ball +16"]
    assert row["endpoint"] == "unresolved" and row["omissions"] == ["unresolved", "ahead", "ahead"]
    for field, wrong in (("omissions", ["ahead"]*3), ("endpoint", "ahead")):
        with monkeypatch.context() as m:
            m.setitem(row, field, wrong)
            with pytest.raises(ValueError, match=field):
                R.verify_decisions(report, *saved)
    with pytest.raises(ValueError, match="feedback"):
        R.verify_decisions(dict(report, feedback=True), *saved)
    report["scores"][key]["late"] = 1/200
    with pytest.raises(ValueError, match="shape"):
        R.verify_scores(out, report["scores"], saved[0])
    (out / "exams/court/work/Return_s1_Live_160000.npz").unlink()
    with pytest.raises(ValueError, match="Missing .*Return_s1_Live_160000"):
        R.readings(out, mixed)
