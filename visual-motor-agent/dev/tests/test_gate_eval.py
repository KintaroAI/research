"""Task 00205. Synthetic inputs only, with no simulator or inference."""
from itertools import product
import json

import numpy as np
import pytest

pytest.importorskip("torch")
import gate_eval as T


MARKS = {d: {name: f"{d}-{name}" for name in T.E.EXAMS} for d in T.E.DOMAINS}
STARTS = dict(e=np.repeat(np.arange(16), 16), s=np.tile(T.E.W.STARTS, 16))


def test_checked_choice_and_checkpoint_pairing(tmp_path):
    n = np.arange(256)
    choices = dict(STARTS, slow_sq=n, combined_sq=n + n % 2, fast=n % 2 == 0)
    for arm, slow in (("Decay", "Court_Before_s1_0"), ("Constant", "Court_Slow_s1_5000")):
        args = ("Court", "discs", arm, 1, 5000, MARKS)
        path, meta = next(T.G.records(tmp_path, *args))
        T.E.save(path, choices, meta)
        fast, sources = next(T.series(tmp_path, tmp_path / "previous", *args))
        np.testing.assert_equal(fast, choices["fast"])
        assert sources["Slow"][0].name == slow
        assert sources["Combined"][0].name == f"Court_{arm}_s1_5000"
        assert sources["Ordinary"][0].name == "Court_Ordinary_s1_5000"
    with pytest.raises(ValueError):
        T.choices(path, dict(meta, frames="different"))
    for change in (dict(fast=np.zeros(256, bool)), dict(combined_sq=n.astype(np.int32)),
                   dict(slow_sq=n - 1), dict(slow_sq=n + 8*4096*255**2)):
        T.E.save(path, dict(choices, **change), meta)
        with pytest.raises(ValueError):
            T.choices(path, meta)
    T.E.save(path, dict(choices, s=choices["s"][::-1]), meta)
    with pytest.raises(AssertionError):
        T.choices(path, meta)
    path.with_suffix(".npz").write_bytes(b"broken")
    with pytest.raises(ValueError, match="damaged"):
        T.choices(path, meta)


def raw(domain, distance):
    kinds = np.array(T.KINDS[domain])
    a = dict(STARTS, ticks=np.array(T.E.TICKS), kinds=kinds,
             sq=np.full((256, 5), distance**2 * 4096),
             dist=np.full((len(kinds), 256, 5), float(distance)))
    if domain == "court":
        a["dist"][0, 200:, 1] = np.nan
    a["found"] = np.isfinite(a["dist"])
    if domain == "discs":
        a.update(cdist=5-a["dist"], cfound=a["found"].copy())
    return a


@pytest.mark.parametrize("domain", ["discs", "court"])
def test_whole_forecast_follows_one_choice_per_start(domain):
    fast = np.arange(256) < 64
    slow, combined = raw(domain, 3), raw(domain, 2)
    combined["found"][-1, 0, 4] = False
    if domain == "discs":
        slow["cfound"][0, 255, 3] = False
    selected = T.select(slow, combined, fast)
    assert set(selected) == set(slow)
    for key in ("dist", "found", "cdist", "cfound"):
        if key in slow:
            np.testing.assert_equal(selected[key][:, :64], combined[key][:, :64])
            np.testing.assert_equal(selected[key][:, 64:], slow[key][:, 64:])
    np.testing.assert_equal(selected["sq"][:64], combined["sq"][:64])
    np.testing.assert_equal(selected["sq"][64:], slow["sq"][64:])
    row = T.E.measure(selected, domain)
    np.testing.assert_allclose(row["rmse"], (4 * .25 + 9 * .75)**.5)
    if domain == "court":
        assert row["ball"][1] == 64 / 200 and row["ball"][0] == 64 / 256
        assert row["second_lost"][4] == 1 / 256
    else:
        assert row["food"][1] == .25
        assert row["centre"][1] == .75 and row["centre"][3] == .75 - 1 / 512
        assert row["second_lost"][4] == 1 / 512


def test_forecast_alignment_and_eligibility(tmp_path):
    path, meta = next(T.A.records(tmp_path, "Discs", "court", "Before", 2, 0, MARKS))
    marker = dict(meta, held={"ball": [1.]*5, "paddle": [1.]*5})
    a = raw("court", 2)
    T.E.save(path, a, marker)
    eligible = {}
    _, summary = T.forecast(path, meta, eligible)
    assert summary["n"][1] == 200
    # Changing which ball is available would keep the denominator and all scores.
    for key in ("dist", "found"):
        a[key][0, [0, 255], 1] = a[key][0, [255, 0], 1]
    T.E.save(path, a, marker)
    with pytest.raises(AssertionError):
        T.forecast(path, meta, eligible)
    T.E.save(path, dict(a, ticks=a["ticks"][::-1]), marker)
    with pytest.raises(AssertionError):
        T.forecast(path, meta, {})


def test_routing_and_ordinary_are_independent_at_the_endpoint(tmp_path, monkeypatch, capsys):
    data = dict(ticks=T.E.TICKS, steps=T.A.STEPS, switch=T.A.SWITCH)
    shape = (4, 2, 5, 5)
    for first, d, arm, view in product(T.A.ORDERS, T.E.DOMAINS, T.A.SPLIT, T.VIEWS):
        prefix = f"{first}_{d}_{arm}_{view}_"
        for field in (*T.E.KINDS[d], "centre", "lost", "second_lost", "rmse"):
            data[prefix + field] = np.full(shape, .25)
        data[prefix + "n"] = np.full(shape, 200)
        if view == "Gate":
            data[prefix + "fast"] = np.full(shape[:3], .5)
    # Both required leads clear exactly three points in the same three exams.
    data["Court_court_Decay_Combined_ball"][:3, :, -1, 1] = .22
    data["Court_discs_Decay_Slow_food"][:3, :, -1, 1] = .22
    data["Court_court_Decay_Ordinary_ball"][:3, :, -1, 1] = .22
    data["Court_discs_Decay_Ordinary_food"][:3, :, -1, 1] = .28  # New task deficit.
    data["Discs_discs_Constant_Ordinary_food"][:, :, -1, 1] = .22  # Beats Ordinary only.
    data["Discs_discs_Constant_Gate_centre"][:] = .80
    data["Discs_discs_Constant_Gate_food"][:, :, :-1] = .80
    monkeypatch.setattr(T.A, "marks", lambda _: MARKS)
    monkeypatch.setattr(T, "collect", lambda *_: data)
    T.main(["--out", str(tmp_path), "--previous", str(tmp_path), "--mixed", str(tmp_path)])
    assert "Old vs Combined" in capsys.readouterr().out
    results = json.loads((tmp_path / "decisions.json").read_text())
    assert len(results["comparisons"]) == 108
    assert results["routing"] == dict(Court=dict(Decay=True, Constant=False), Discs=dict(Decay=False, Constant=False))
    assert results["ordinary"] == dict(Court=dict(Decay=False, Constant=False), Discs=dict(Decay=False, Constant=True))
    row = results["comparisons"]["Court court Decay Gate minus Combined ball +16"]
    assert row["endpoint"] == "ahead" and row["verdict"] == "unresolved"
    assert len(row["omissions"]) == 5
    with np.load(tmp_path / "worlds.npz") as f:
        assert f["Court_discs_Decay_Gate_fast"].shape == (4, 2, 5)
    for key in ("Court_court_Decay_Slow_ball", "Court_discs_Decay_Combined_food"):
        data[key][:3, :, -1, 1] = .28
        assert not T.decisions(data)["routing"]["Court"]["Decay"]
        data[key][:3, :, -1, 1] = .25
    data["Court_court_Decay_Slow_n"][0, 1, 4, 1] = 199
    with pytest.raises(AssertionError):
        T.decisions(data)
