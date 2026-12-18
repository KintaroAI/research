"""Task 00206. Synthetic archive, frozen-model identity and separate endpoint decisions."""
from itertools import product
import json

import numpy as np
import pytest

pytest.importorskip("torch")
import switch_gate_eval as S


MARKS = {"court": {"work": "test"}}
STARTS = dict(e=np.repeat(np.arange(16), 16), s=np.tile(S.E.W.STARTS, 16))


def choice_record(root, seed, step, arm):
    path, meta = next(S.G.records(root, "Court", "court", arm, seed, step, MARKS))
    take = np.arange(256) < (128 if arm == "Ordinary" else 0)
    slow = np.full(256, seed, np.int64)
    raw = dict(STARTS, slow_sq=slow, combined_sq=slow + (~take), fast=take)
    S.E.save(path, raw, meta)
    return path, meta, raw


def test_paired_errors_across_methods_and_ages(tmp_path):
    frozen = {}
    for arm, step in (("Ordinary", 2000), ("Decay", 2000), ("Ordinary", 5000)):
        path, meta, raw = choice_record(tmp_path, 1, step, arm)
        assert meta["tie"] == ("ordinary" if arm == "Ordinary" else "combined")
        np.testing.assert_array_equal(S.choice(path, meta, frozen), raw["fast"])
        # Both errors shift by the same amount. The unchanged choice hides a wrong switch.
        altered = dict(raw, slow_sq=raw["slow_sq"]+1, combined_sq=raw["combined_sq"]+1)
        S.E.save(path, altered, meta)
        with pytest.raises(AssertionError, match="Frozen errors"):
            S.choice(path, meta, frozen)
    S.E.save(path, dict(raw, fast=~raw["fast"]), meta)
    with pytest.raises(ValueError, match="mask"):
        S.choice(path, meta, frozen)
    S.E.save(path, raw, dict(meta, tie="combined"))
    with pytest.raises(ValueError, match="differs"):
        S.choice(path, meta, frozen)
    path, meta, raw = choice_record(tmp_path, 2, 5000, "Ordinary")
    np.testing.assert_array_equal(S.choice(path, meta, frozen), raw["fast"])


def test_joint_forecasts_and_previous_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(S.A, "ORDERS", ("Court",))
    monkeypatch.setattr(S.E, "DOMAINS", ("court",))
    monkeypatch.setattr(S.E, "EXAMS", {"work": 1001})
    out, previous, gated = (tmp_path / x for x in ("switch", "forecasts", "gated"))
    prior = dict(ticks=S.E.TICKS, steps=S.A.STEPS, switch=S.A.SWITCH)
    for seed, step in product((1, 2), S.A.STEPS):
        choice_record(out, seed, step, "Ordinary")
        choice_record(gated, seed, step, "Decay")
    for arm, seed in product(("Before", "Ordinary", "Decay"), (1, 2)):
        # Frozen hits only the last 72 eligible balls. Ordinary hits the first 128.
        dist = np.full((2, 256, 5), 3.)
        hits = slice(128, 200) if arm == "Before" else slice(128)
        dist[0, hits] = 2.
        dist[0, 200:] = np.nan
        raw = dict(STARTS, ticks=S.E.TICKS, kinds=np.array(["ball", "paddle"]),
                   dist=dist, found=np.isfinite(dist), sq=np.full((256, 5), 4096))
        row = S.E.measure(raw, "court")
        if arm == "Before":
            for name, value in dict(row, fast=0.).items():
                prior[f"Court_court_Decay_Gate_{name}"] = np.broadcast_to(value, (1, 2, 5, *np.shape(value)))
        for step in S.A.steps(arm):
            path, meta = next(S.A.records(previous, "Court", "court", arm, seed, step, MARKS))
            S.E.save(path, raw, dict(meta, held={k: row[k] for k in ("ball", "paddle")}))
    np.savez(gated / "worlds.npz", **prior)
    data = S.collect(out, previous, gated, MARKS)
    for view, hits in (("Frozen", 72), ("Ordinary", 128), ("Gate", 200), ("Decay", 72)):
        np.testing.assert_equal(data[f"Court_court_{view}_ball"], hits/200)
    assert data["Court_court_Gate_fast"].shape == (1, 2, 5)
    np.testing.assert_equal(data["Court_court_Gate_fast"], .5)
    assert "Court_court_Decay_fast" not in data
    prior["Court_court_Decay_Gate_fast"] = np.ones((1, 2, 5))
    np.savez(gated / "worlds.npz", **prior)
    with pytest.raises(AssertionError):
        S.collect(out, previous, gated, MARKS)


def test_primary_rule_and_improvement_are_separate(tmp_path, monkeypatch, capsys):
    data = dict(ticks=S.E.TICKS, steps=S.A.STEPS, switch=S.A.SWITCH)
    for first, d, view in product(S.A.ORDERS, S.E.DOMAINS, S.VIEWS):
        key = f"{first}_{d}_{view}_"
        for field in (*S.E.KINDS[d], "lost", "second_lost", "centre", "rmse"):
            data[key + field] = np.full((4, 2, 5, 5), .25)
        data[key + "n"] = np.full((4, 2, 5, 5), 200)
        if view == "Gate":
            data[key + "fast"] = np.full((4, 2, 5), .5)
    # Exactly three points on both seeds in three common recordings at 20k.
    data["Court_court_Ordinary_ball"][:3, :, -1, 1] = .22
    data["Court_discs_Frozen_food"][:3, :, -1, 1] = .22
    data["Discs_court_Decay_ball"][:3, :, -1, 1] = .22
    # Neither early gains nor the centre reader can satisfy the routing test.
    data["Discs_discs_Gate_centre"][:] = .90
    data["Discs_discs_Gate_food"][:, :, :-1, :] = .90
    data["Discs_court_Frozen_ball"][:] = .05
    monkeypatch.setattr(S.A, "marks", lambda _: MARKS)
    monkeypatch.setattr(S, "collect", lambda *_: data)
    S.main(["--out", str(tmp_path), "--mixed", str(tmp_path), "--previous", str(tmp_path),
            "--gated", str(tmp_path)])
    assert "New vs Decay" in capsys.readouterr().out
    results = json.loads((tmp_path / "decisions.json").read_text())
    assert len(results["comparisons"]) == 54
    assert results["routing"] == dict(Court=True, Discs=False)
    assert results["decay"] == dict(Court=False, Discs=True)
    row = results["comparisons"]["Court court Gate minus Ordinary ball +16"]
    assert row["endpoint"] == "ahead" and row["verdict"] == "unresolved"
    assert row["omissions"] == ["unresolved"] * 5
    for key in ("Court_court_Frozen_ball", "Court_discs_Ordinary_food"):
        data[key][:3, :, -1, 1] = .28
        assert not S.decisions(data)["routing"]["Court"]
        data[key][:3, :, -1, 1] = .25
    data["Discs_discs_Decay_food"][:3, :, -1, 1] = .28
    assert not S.decisions(data)["decay"]["Discs"]
