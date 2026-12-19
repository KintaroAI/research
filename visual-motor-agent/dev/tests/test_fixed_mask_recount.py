"""Independently check both mask reports on saved detector records, without running a model."""
from itertools import product
import json

import numpy as np
import pytest

from cadence_recount import COPIES, STARTS
import fixed_mask_recount as R


def test_ordinary_reuses_short_labels_and_exposure_depends_on_seed():
    ordinary = {label: (meta, key) for label, meta, key, *_ in R.series("Ordinary", "court")}
    assert len(ordinary) == 12
    meta, key = ordinary["Short_s2_Live_238000"]
    assert key == "Ordinary_Live_discs_court_"
    assert meta["arm"] == "Short" and meta["exposure"] == 118000
    split = {label: meta for label, meta, *_ in R.series("Split", "court")}
    assert split["Split_s1_Live_238000"]["exposure"] == 120000
    assert split["Split_s2_Live_238000"]["last"] == "discs"


def detections(d, hits, reference=False):
    offsets = (*R.TICKS, 64, 100) if reference else R.TICKS
    dist = np.full((len(R.KINDS[d]), 256, len(offsets)), 3.)
    if d == "court":
        dist[0, 200:] = np.nan
    dist[0, :hits, 1] = 2.
    present = np.isfinite(dist)
    dist[:, 100] = 0
    present[:, 100] = False
    raw = dict(e=COPIES, s=STARTS, kinds=R.KINDS[d], ticks=offsets,
               sq=np.full((256, len(offsets)), 1024.), dist=dist, found=present)
    if d == "discs":
        centre = present.copy()
        centre[:, :, -1] = False
        raw.update(cdist=dist, cfound=centre, area=np.ones_like(dist))
    return raw


def create_archives(folder, routed=False):
    pytest.importorskip("torch")
    import fixed_mask_eval as M

    names = ("Split", "Ordinary", "Routed" if routed else "Alternating")
    roots = {name: folder / name for name in names}
    mixed = folder / "mixed"
    for d, (name, seed) in product(R.KINDS, R.EXAMS.items()):
        path = mixed / "exams" / d / name / "Mixed_s1_140000"
        meta = dict(domain=d, exam=name, seed=seed, batch=64, starts=256, ticks=M.E.TICKS,
                    life="Mixed_s1", run="Mixed_s1", training_seed=1, step=140000, global_step=140000,
                    exposure=70000, frames=f"{d}-{name}")
        M.E.save(path, detections(d, 0, reference=True), meta)
    marks = M.marks(mixed)
    for arm, d, seed in product(roots, R.KINDS, (1, 2)):
        for cycle, last, _ in M.C.snapshots("Short", seed):
            hits = 40
            if arm != "Ordinary" and d == "discs" and last == "court":
                hits += 24
            if arm == "Split" and d == "court":
                if last == "discs" and cycle == 160000:
                    hits += 18
                if last == "court" and cycle == 240000:
                    hits -= 7
            if arm == "Routed":
                # Only the second world may have changed across the pair.
                hits = 80 if d == M.FIRST[seed] or d != last else 85
            raw = detections(d, hits)
            held = {kind: [0.]*3 for kind in R.KINDS[d]}
            held[R.KINDS[d][0]][1] = hits / (200 if d == "court" else 512)
            for path, expected in M.records(roots[arm], arm, seed, cycle, last, d, marks):
                M.E.save(path, raw, dict(expected, held=held))
    for arm in (("Routed",) if routed else ("Split", "Alternating")):
        args = ["--out", str(roots[arm]), "--ordinary", str(roots["Ordinary"]), "--summary",
                "--mixed", str(mixed), "--arm", arm]
        if arm == "Split":
            args.extend(["--other", str(roots["Alternating"])])
        if arm == "Routed":
            args.extend(["--other", str(roots["Split"])])
        M.main(args)
    return roots, mixed


def test_recount_and_reject_wrong_verdict_scores_and_metadata(tmp_path, capsys):
    roots, mixed = create_archives(tmp_path)
    alt, split = roots["Alternating"], roots["Split"]
    R.recount(alt, "Alternating", mixed, roots["Ordinary"])
    R.recount(split, "Split", mixed, roots["Ordinary"], alt)
    output = capsys.readouterr().out
    assert "192 records, 18 comparisons" in output and "288 records, 36 comparisons" in output
    report = json.loads((split / "decisions.json").read_text())
    assert report["primary"]["retention"] and not report["primary"]["both"]
    assert not report["endpoint"]["no_deficit"]
    assert [vote["retention"] for vote in report["omissions"]] == [False, True, True]
    assert report["scores"]["Ordinary_Live_court_discs_area"]["mean"][1][-1] is None

    values = R.readings(roots, mixed)
    report["omissions"][1]["ball"] = False
    with pytest.raises(ValueError, match="omit 200000"):
        R.verify_decisions(report, "Split", *values)
    report["omissions"][1]["ball"] = True
    row = report["comparisons"]["Split minus Alternating after discs court ball +16"]
    row["omissions"][0] = "ahead"
    with pytest.raises(ValueError, match="omissions"):
        R.verify_decisions(report, "Split", *values)
    row["omissions"][0] = "unresolved"
    row["endpoint_mean"][0] = .1
    with pytest.raises(AssertionError, match="endpoint_mean"):
        R.verify_decisions(report, "Split", *values)
    report["scores"]["Split_Live_court_discs_area"]["mean"][1][-1] = 0
    with pytest.raises(AssertionError, match="area mean"):
        R.verify_scores(split, report["scores"], values[0])
    marker = split / "exams/court/work/Split_s1_Live_158000.json"
    marker.write_text(json.dumps(dict(json.loads(marker.read_text()), exposure=78000)))
    with pytest.raises(ValueError, match="exposure"):
        R.readings(roots, mixed)


def test_routed_controls_and_identical_idle_readings(tmp_path, capsys):
    pytest.importorskip("torch")
    import fixed_mask_eval as M

    roots, mixed = create_archives(tmp_path, routed=True)
    out = roots["Routed"]
    R.recount(out, "Routed", mixed, roots["Ordinary"], roots["Split"])
    assert "24 first-world recording pairs" in capsys.readouterr().out
    report = json.loads((out / "decisions.json").read_text())
    assert report["controls"] == ["Ordinary", "Split"]
    assert report["primary"]["both"]
    # Redo the digest too. A tiny raw change must fail even if hits and means are unchanged.
    for seed, domain in ((1, "court"), (2, "discs")):
        path = out / "exams" / domain / "work" / f"Routed_s{seed}_Live_200000"
        marker = json.loads(path.with_suffix(".json").read_text())
        assert marker["route"] == domain and marker["mask_sha256"] == R.PARTITION
        with np.load(path.with_suffix(".npz")) as saved:
            rows = dict(saved)
        rows["sq"][0, 0] += 1
        rows["sq"][1, 0] -= 1
        M.E.save(path, rows, marker)
        with pytest.raises(AssertionError, match="Routed sq changed"):
            R.readings({"Routed": out}, mixed)
        rows["sq"][0, 0] -= 1
        rows["sq"][1, 0] += 1
        M.E.save(path, rows, marker)
    marker["route"] = "court"
    path.with_suffix(".json").write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="route"):
        R.readings({"Routed": out}, mixed)
