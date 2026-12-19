"""Task 00216. Past-only inference, phase matching and inclusive skill checks."""
from fractions import Fraction
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import learning_mask_eval as V


def test_selection_excludes_future_keeps_ties_and_obeys_known(monkeypatch):
    e, s = np.array([1, 0, 2]), np.array([34, 33, 32])
    frames = np.zeros((3, 40, 64, 64), np.uint8)
    for i, (copy, tick) in enumerate(zip(e, s)):
        frames[copy, tick-31:tick-7] = np.arange(24)[:, None, None]
        frames[copy, tick-7:tick+1] = [0, 255, 0][i]
    frames[2, 29:33] = 255
    exam = SimpleNamespace(regular=lambda: (e, s), frames=frames)

    def dream(context, h, colour):
        assert h == 8 and context.shape[1:] == (24, 64, 64)
        np.testing.assert_array_equal(context[:, :, 0, 0].numpy(), np.tile(np.arange(24), (len(context), 1)))
        return torch.full_like(context[:, :h], colour)

    monkeypatch.setattr(V.A, "BATCH", 2)
    models = {r: SimpleNamespace(model=SimpleNamespace(dream=lambda x, h, i=i: dream(x, h, 255*i)))
              for i, r in enumerate(V.A.ROUTES)}
    choice, error = V.classify(models, exam, "court", "Auto")
    total = 8*64**2*255**2
    assert choice.tolist() == [0, 1, 0]
    assert error.tolist() == [[0, total], [total, 0], [total//2, total//2]]
    for copy, tick in zip(e, s):
        frames[copy, tick+1:] = 255
    for rule, expected in (("Auto", choice), ("Known", [1, 1, 1])):
        got, squared = V.classify(models, exam, "discs", rule)
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(squared, error)


def raw(domain, route):
    e, s, _ = V.A.indices(domain, V.A.ANCHOR)
    kinds = np.repeat(V.E.KINDS[domain], 2 if domain == "discs" else 1)
    shape = len(kinds), 256, 3
    dist = np.full(shape, 2.)
    found = np.full(shape, route == domain)
    out = dict(e=e, s=s, ticks=V.C.TICKS, kinds=kinds, dist=dist, found=found,
               sq=np.full((256, 3), float(route != domain)))
    if domain == "discs":
        out.update(cdist=dist, cfound=found, area=np.ones(shape))
    return out


@pytest.mark.parametrize("rule", ["Auto", "Known"])
def test_both_forecasts_selection_resume_and_corrupt_selection(tmp_path, monkeypatch, rule):
    run = f"Cold{rule}_s2"
    step = 38000
    monkeypatch.setattr(V.M, "checkpoints", lambda _: (step,))
    monkeypatch.setattr(V.E, "EXAMS", {"work": 1001})
    marks = {d: {"work": d} for d in V.A.ROUTES}
    exams = {d: SimpleNamespace(domain=d, regular=lambda: V.A.indices("court", 63)[:2]) for d in marks}
    monkeypatch.setattr(V.F, "env", lambda d: d)
    monkeypatch.setattr(V.E, "exam_for", lambda d, _: exams[d])
    monkeypatch.setattr(V.E, "fingerprint", lambda exam: exam.domain)
    monkeypatch.setattr(V, "adapter", lambda *args: SimpleNamespace(route=args[-1], close=lambda: None))
    calls = []

    def score(model, exam):
        calls.append((model.route, exam.domain))
        return raw(exam.domain, model.route)

    def classify(pair, exam, d, rule):
        error = np.tile([[0, 0], [10, 9]], (128, 1))
        choice = error.argmin(1) if rule == "Auto" else np.full(256, V.A.ROUTES.index(d))
        return choice.astype(np.int8), error

    monkeypatch.setattr(V, "classify", classify)
    monkeypatch.setattr(V.C, "score", score)
    # One path published, then training exits. Never use a stale second path.
    (tmp_path / f"{run}.status").write_text("1")
    for r in V.A.ROUTES:
        folder = tmp_path / run / r
        folder.mkdir(parents=True)
        (folder / f"ckpt_{step:08d}.pt").write_bytes(r.encode())
        if r == "court":
            with pytest.raises(RuntimeError, match="missing"):
                V.evaluate(tmp_path, run, marks, follow=True)
    V.evaluate(tmp_path, run, marks, follow=True)
    V.evaluate(tmp_path, run, marks)
    assert len(calls) == 4 and len(set(calls)) == 4
    for d in V.A.ROUTES:
        saved, choice, error = V.load(tmp_path, run, step, d, "work", marks)
        assert error.shape == (256, 2) and choice.shape == (256,)
        for r in V.A.ROUTES:
            for k, v in raw(d, r).items():
                np.testing.assert_array_equal(saved[r][k], v)
        values = V.C.measure(saved["selected"], d)
        target = V.E.KINDS[d][0]
        rate = .5 if rule == "Auto" else 1.
        assert values[target] == [rate]*3 and values["lost"] == [1-rate]*3
        if d == "discs":
            assert values["centre"] == [rate]*3
    # A valid checksum and unchanged accuracy cannot excuse an inconsistent raw row.
    path = tmp_path / "exams" / "discs" / "work" / f"{run}_{step}"
    with np.load(path.with_suffix(".npz")) as f:
        data = dict(f)
    data["selected_sq"][2, 1] += 1
    V.E.save(path, data, json.loads(path.with_suffix(".json").read_text()))
    with pytest.raises(AssertionError, match="sq"):
        V.load(tmp_path, run, step, "discs", "work", marks)
    (folder / f"ckpt_{step:08d}.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        V.evaluate(tmp_path, run, marks)


def test_accuracy_equal_recordings_inclusive_thresholds_and_cold_floors():
    rows = [dict(ball=[0., 1., 0.], n=[11, 1, 5]), dict(ball=[0., .6, 0.], n=[11, 200, 5])]
    rate = V.accuracy(rows, "court")
    assert rate == Fraction(80, 100)
    warm = ("Warm", 2, "discs", "court", rate)
    limit, above = Fraction(83, 100), Fraction(831, 1000)
    assert V.decision(*warm, limit, limit)["passed"]
    assert not V.decision(*warm, above, limit)["passed"]
    assert not V.decision(*warm, rate, above)["passed"]
    for d, floor in (("court", Fraction(1, 5)), ("discs", Fraction(1, 10))):
        args = ("Cold", 1, "court", d)
        assert V.decision(*args, floor, floor + Fraction(3, 100), None)["passed"]
        assert not V.decision(*args, floor-Fraction(1, 1000), floor, None)["passed"]
    assert V.means([{"area": [1., 1., 1.]}, {"area": [2., np.nan, 1.]}])["area"] == [1.5, None, 1.]


def test_summary_phase_order_and_fixed_240k_reference(tmp_path, monkeypatch):
    marks = {d: {n: d+n for n in V.E.EXAMS} for d in V.A.ROUTES}
    monkeypatch.setattr(V, "digests", lambda *_: ["a", "b"])
    seen = set()

    def previous(path, meta, available):
        assert meta["step"] == 240000
        assert meta["last"] == ("court" if meta["training_seed"] == 2 else "discs")
        d = meta["domain"]
        a = raw(d, d)
        available[d, meta["exam"]] = np.isfinite(a["dist"])
        seen.add((d, meta["exam"], meta["training_seed"]))
        return V.C.measure(a, d)

    def load(out, run, step, d, name, fingerprints, weights):
        # Only the first sampled checkpoint in each life misses its target, on recording 1001.
        bad = step in (14000, 38000) and name == "work"
        a = raw(d, None if bad else d)
        return {"selected": a}, np.zeros(256, np.int8), np.zeros((256, 2), np.int64)

    monkeypatch.setattr(V.F, "read_record", previous)
    monkeypatch.setattr(V, "load", load)
    data = V.collect(tmp_path, tmp_path, marks)
    assert len(seen) == 16 and len(data["decisions"]) == 16
    assert data["skill"] == dict(Warm=False, Cold=True)
    for row in data["decisions"]:
        early = row["last"] == ("court" if row["seed"] == 1 else "discs")
        assert row["known"] == row["auto"] == (11/12 if early else 1.)
        assert row["passed"] == (row["start"] == "Cold" or not early)
        assert row["previous"] == (1. if row["start"] == "Warm" else None)
    assert data["scores"]["ColdAuto_s2"]["38000"]["discs"]["food"] == [.75]*3
    assert data["phases"]["ColdAuto_s2"]["discs"]["discs"]["area"] == [None]*3
    assert data["phases"]["WarmKnown_s1"]["court"]["court"]["lost"] == [1/12]*3
    json.dumps(data, allow_nan=False)
