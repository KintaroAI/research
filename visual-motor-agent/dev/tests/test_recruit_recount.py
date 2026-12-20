"""Task 00219. Synthetic records with disjoint winners and unequal visibility."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

import recruit_recount as R
import recruit_forecast as F


def test_schedule_and_copy_overlap(monkeypatch):
    assert sum(len(steps) for _, _, steps in R.RUNS.values()) * 3 * len(R.EXAMS) == 600
    assert all(tuple(F.steps(run)) == steps for run, (_, _, steps) in R.RUNS.items())
    assert set(R.RUNS) == set(F.SPECS)
    assert R.MASK == F.MASK_HASH
    monkeypatch.setattr(R.R, "COPIES", np.array([0, 1]))
    monkeypatch.setattr(R.R, "STARTS", np.array([1, 2]))
    xy = np.tile([15, 30], (2, 40, 1))
    xy[1, 10:, :] += [3, 4]
    xy[1, 34:, 0] += 10
    frames = R.orbit._paint(xy)
    exam = SimpleNamespace(frames=frames, centres=xy)
    expected = R.copy_truth(exam)
    np.testing.assert_array_equal(expected["dist"], [[[0]*3, [5, 5, np.sqrt(185)]]])
    np.testing.assert_array_equal(expected["sq"][1], np.array([102, 102, 162]) * 203**2)
    frames[0, 9] = 0
    with pytest.raises(AssertionError):
        R.copy_truth(exam)


def fixture(domain, visible=256):
    data = {}
    truth = None
    error = np.tile([[0, 0, 0], [5, 1, 1], [2, 1, 0], [1, 4, 2]], (64, 1)).astype(np.int64)
    choice = np.tile([0, 1, 2, 0], 64).astype(np.int8)
    eligible = np.ones((len(R.KINDS[domain]), 256, 3), bool)
    if domain == "court":
        eligible[0, visible:] = False
    routes = (*R.ROUTES, "copy") if domain == "orbit" else R.ROUTES
    for i, route in enumerate(routes):
        # Each learned path hits at just one horizon. Missing detections on B at
        # +32 have zero distance, and the square copy hits at all three horizons.
        dist = np.where(eligible, 2. if route == "copy" else 3., np.nan)
        found = eligible.copy()
        if route != "copy":
            dist[..., i] = np.where(eligible[..., i], 2., np.nan)
            if i == 1:
                dist[..., 2] = np.where(eligible[..., 2], 0., np.nan)
                found[..., 2] = False
        values = dict(dist=dist, found=found, sq=np.full((256, 3), i * 4096.))
        if route == "copy":
            truth = {k: a.copy() for k, a in values.items()}
        if domain == "discs":
            values.update(cdist=dist.copy(), cfound=found.copy(), area=np.ones_like(dist))
        values.update(e=R.R.COPIES, s=R.R.STARTS, ticks=np.array(R.TICKS), kinds=np.array(R.KINDS[domain]))
        data.update({f"{route}_{k}": v for k, v in values.items()})
    data.update(error=error, choice=choice, label=np.full_like(choice, R.ROUTES.index(domain)))
    return data, eligible, truth


@pytest.mark.parametrize("rule", ["Base", "Known", "Hunger", "Plain"])
def test_path_assignment_and_marker(rule):
    data, eligible, truth = fixture("discs")
    hits = [0, 1, 0] if rule in ("Base", "Known") else [.5, .25, .25]
    marker = dict(held=dict(food=hits, poison=hits))
    args = data, marker, rule, "discs", eligible, truth
    rows, counts, ties = R.recount(*args)
    assert ties == 128 and counts.tolist() == [128, 64, 64]
    np.testing.assert_array_equal(rows["automatic"]["lost"], [0, 0, .25])
    np.testing.assert_array_equal(rows["automatic"]["centre"], [.5, .25, .25])
    np.testing.assert_array_equal(rows["automatic"]["rmse"], [np.sqrt(.75)]*3)
    np.testing.assert_array_equal(rows["known"]["food"], [0, 1, 0])
    for key, index in (("choice", 0), ("choice", 1), ("label", 2)):
        data[key][index] += 1
        with pytest.raises(AssertionError):
            R.recount(*args)
        data[key][index] -= 1
    marker["held"]["food"] = [1, 0, 0]
    with pytest.raises(AssertionError, match="Selected"):
        R.recount(*args)


def test_orbit_copy_and_old_world_reference():
    data, eligible, truth = fixture("orbit")
    data["copy_sq"][3, 2] += 1
    with pytest.raises(AssertionError, match="Orbit copy"):
        R.recount(data, {}, "Plain", "orbit", eligible, truth)
    data, eligible, _ = fixture("court", 230)
    data["discs_dist"][0, -1] = 1
    with pytest.raises(AssertionError, match="eligible"):
        R.recount(data, {}, "Plain", "court", eligible, None)


def test_recount_archives_and_equally_weighted_scores(tmp_path, monkeypatch):
    run, step = "Plain_s1", 244000
    monkeypatch.setattr(R, "RUNS", {run: ("Plain", 1, (step,))})
    mask = b"test partition"
    (tmp_path / "mask.bin").write_bytes(mask)
    monkeypatch.setattr(R, "MASK", hashlib.sha256(mask).hexdigest())
    monkeypatch.setattr(F, "MASK_HASH", R.MASK)
    for r in R.ROUTES:
        path = tmp_path / run / r / f"ckpt_{step:08d}.pt"
        path.parent.mkdir(parents=True)
        path.write_bytes(r.encode())
    weights = F.digests(tmp_path, run, step)
    refs = {}
    monkeypatch.setattr(R, "reference", lambda mixed, d, name: refs[d, name])
    marks = {d: dict(R.EXAMS) for d in R.ROUTES}
    scores, paths, routing = {}, {}, {}
    for d in R.ROUTES:
        for name in R.EXAMS:
            visible = 5 if name == "work" else 256
            data, eligible, truth = fixture(d, visible)
            refs[d, name] = eligible, marks[d][name], truth
            path, meta = F.record(tmp_path, run, step, d, name, marks, weights)
            held = {k: [.5, .25, .25] for k in R.KINDS[d]}
            if d == "court" and name == "work":
                held["ball"] = [.6, .2, .2]
            F.E.save(path, data, dict(meta, held=held))
        key = R.KINDS[d][0]
        hits = [.525, .2375, .2375] if d == "court" else [.5, .25, .25]
        scores[d] = {key: hits}
        routes = {r: {key: np.eye(3)[j].tolist()} for j, r in enumerate(R.ROUTES)}
        routes.update(automatic=scores[d], selected=scores[d], known=routes[d])
        if d == "orbit":
            routes["copy"] = dict(square=[1]*3)
        paths[d] = routes
        routing[d] = dict(n=1024, counts=[512, 256, 256], ties=512)
    report = {k: {run: {str(step): v}} for k, v in
              dict(scores=scores, paths=paths, routing=routing).items()}

    def verify():
        (tmp_path / "skills.json").write_text(json.dumps(report))
        return R.check(tmp_path, tmp_path)

    assert verify() == 12
    for table, field in ((routing["orbit"], "ties"), (scores["court"], "ball"),
                         (paths["discs"]["orbit"], "food"), (paths["orbit"]["copy"], "square")):
        saved = table[field]
        table[field] = 3 if field == "ties" else [0, 0, 0]
        with pytest.raises(AssertionError):
            verify()
        table[field] = saved
