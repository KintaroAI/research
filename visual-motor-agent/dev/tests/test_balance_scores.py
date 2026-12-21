"""CPU checks of the four balance decisions and the saved-pixel readers."""
import json

import numpy as np
import pytest
import torch

import balance_scores as B
import cross_discs


def row(saves):
    return dict(saves=saves, checkpoints={str(t): dict(pct=dict(A=90., Discs=50.)) for t in saves})


def test_quarter_compares_two_distinct_controls(tmp_path):
    arms = {k: row(B.SAVES["Quarter"]) for k in ("Quarter", "Live")}
    arms["G240"] = row([0, 240000, 246000])
    paths = {}
    for name, item in arms.items():
        folder = tmp_path/name
        folder.mkdir()
        paths[name] = folder
        torch.save(dict(weights=torch.tensor([1., 2.])), folder/"0.pt")
        torch.save(dict(weights=torch.tensor([4., -2.])), folder/"240000.pt")
    distance = B.distances(paths)
    assert distance == {k: 5. for k in paths}
    trial = B.rates(arms["Quarter"], 240000)
    trial.update(A=84., Discs=40.)
    B.rates(arms["Live"], 240000).update(A=89., Discs=45.)
    B.rates(arms["G240"], 240000).update(A=89., Discs=8.)
    result = B.quarter(arms, distance)
    assert result["protective"] and result["competitive"]
    assert result["food_drop_pp"] == 10. and result["a_drop_pp"] == 5.
    assert result["vs_live_pp"] == dict(A=-5., Discs=-5.)
    B.rates(arms["G240"], 240000)["A"] = 89.1
    assert not B.quarter(arms, distance)["protective"]
    trial.update(A=99., Discs=39.)
    assert not B.quarter(arms, distance)["competitive"]
    torch.save(dict(weights=torch.tensor([2., 1.])), paths["Live"]/"0.pt")
    with pytest.raises(ValueError, match="starting weights"):
        B.distances(paths)


def test_acquisition_uses_disagreements_and_endpoint_retention():
    arms = {k: row(B.SAVES[k]) for k in B.THIRD}
    for arm in arms.values():
        for t in arm["saves"]:
            B.rates(arm, t)["D"] = 7.
        arm["checkpoints"]["96000"]["pairs"] = dict(
            disagree=dict(both=60, total=100), all=dict(both=100, total=100))
        B.rates(arm, 96000).update(A=85., Discs=40., D=70.)
    B.rates(arms["Standard"], 3000)["D"] = 72.
    B.rates(arms["Reduced"], 96000)["D"] = 69.
    B.rates(arms["Dual"], 96000)["D"] = 72.
    arms["Dual"]["checkpoints"]["96000"]["pairs"]["disagree"]["both"] = 59
    summary = B.third(arms)["arms"]
    assert summary["Standard"]["success"] and summary["Standard"]["first_70"] == 3000
    assert summary["Reduced"]["first_70"] is None and summary["Reduced"]["delay_ticks"] is None
    assert not summary["Reduced"]["success"] and not summary["Dual"]["success"]
    assert summary["Dual"]["delay_ticks"] == 93000 and summary["Dual"]["vs_standard_pp"] == 2
    for key, low in (("A", 84.), ("Discs", 39.)):
        value = B.rates(arms["Standard"], 96000)
        old, value[key] = value[key], low
        assert not B.third(arms)["arms"]["Standard"]["success"]
        value[key] = old
    for arm in arms.values():
        B.rates(arm, 0)["D"] = 73.
    assert B.third(arms)["arms"]["Dual"]["first_70"] == 0


def test_replay_uses_before_visit_minimum_and_equal_letter_exposure():
    trial = row(B.SAVES["DualReplay"])
    prior = row(trial["saves"])
    live = row(B.SAVES["Quarter"])
    B.rates(trial, 122000)["Discs"] = 40.
    B.rates(trial, 245000).update(A=85., Discs=55.)
    B.rates(trial, 246000)["Discs"] = 20.
    B.rates(prior, 81000)["Discs"] = 35.
    result = B.dual_replay(trial, prior, live)
    assert result["protective"] and result["added"]
    assert result["vs_replay_pp"] == 5. and result["food_gain_pp"] == 5.
    assert result["endpoint"]["DualReplay"]["Discs"] == 20.
    B.rates(trial, 246000)["A"] = 84.
    result = B.dual_replay(trial, prior, live)
    assert not result["protective"] and result["added"]
    B.rates(trial, 246000)["A"] = 90.
    B.rates(trial, 245000)["Discs"] = 54.99
    result = B.dual_replay(trial, prior, live)
    assert result["protective"] and not result["added"]


def test_long_uses_original_fork_and_cumulative_absence():
    earlier = {k: row(B.SAVES["Quarter"]) for k in ("Live", "Slow")}
    discs = row([959500, 960000, 1056000, 1200000, 1202000])
    main = row(B.SAVES["Long"])
    trial = {k: row(B.SAVES[k]) for k in ("Long", "LongSlow")}
    B.rates(discs, 959500)["Discs"] = 1.
    B.rates(discs, 1056000)["Discs"] = 39.
    B.rates(earlier["Live"], 240000)["Discs"] = 45.
    B.rates(trial["Long"], 0)["Discs"] = 45.
    B.rates(trial["Long"], 510000)["Discs"] = 39.
    B.rates(trial["Long"], 760000).update(A=85., Discs=40.)
    B.rates(trial["LongSlow"], 760000)["A"] = 84.9
    B.rates(main, 760000)["Discs"] = 30.
    result = B.long_gap(trial, main, earlier, discs)
    assert result["first_below"] == dict(Long=750000, LongSlow=None, Main=96000)
    assert result["preserved"] and not result["slow_preserved"] and result["improved"]
    B.rates(main, 760000)["A"] = 90.1
    assert not B.long_gap(trial, main, earlier, discs)["improved"]
    B.rates(trial["Long"], 0)["Discs"] = 50.
    with pytest.raises(ValueError, match="continuation"):
        B.long_gap(trial, main, earlier, discs)


def test_three_world_pixels_partial_then_full(tmp_path, monkeypatch):
    original = B.C.data.exam

    def small(test):
        ex = original(test)
        return {k: ex[k][:, :1] for k in ("history", "future")}

    def movie(rate, length=8):
        return np.full((1, length, 64, 64), rate, np.uint8)

    monkeypatch.setattr(B.C.S, "STARTS", 1)
    monkeypatch.setattr(B.C.data, "exam", small)
    monkeypatch.setattr(cross_discs, "ROWS", 1)
    monkeypatch.setattr(cross_discs, "cases", lambda: (movie(2, 24), movie(100)))
    monkeypatch.setattr(cross_discs, "score", lambda x: dict(food=dict(held=int(x[0, -1, 0, 0])/100)))
    for name in B.THIRD:
        folder = tmp_path/name
        folder.mkdir()
        saves = B.SAVES[name]
        info = dict(arm=name, tests=["A", "D", "Discs"], saves=saves)
        (folder/"info.json").write_text(json.dumps(info))
        for test in ("A", "D"):
            ex = small(test)
            correct = B.C.data.render(ex["future"])
            copy = B.C.data.render(np.broadcast_to(ex["history"][:, :, -1:], ex["future"].shape))
            np.savez(folder/f"{test}_optical.npz", pixels=correct)
            for t in saves:
                actual = copy if test == "D" and t == 0 else correct
                np.savez(folder/f"{test}_forecast_{t}.npz", pixels=actual)
        for key in ("optical", *(f"forecast_{t}" for t in saves)):
            np.savez(folder/f"Discs_{key}.npz", pixels=movie(60))
        if name == "Standard":
            with pytest.raises(ValueError, match="complete"):
                B.study(tmp_path)
            partial = B.tables(tmp_path, arm=name)
            assert partial == json.loads((folder/"scores.json").read_text())
            assert not (tmp_path/"summary.json").exists()
    report = B.tables(tmp_path)
    assert report == json.loads((tmp_path/"summary.json").read_text())
    assert report["arms"]["Standard"] == partial
    end = partial["checkpoints"]["96000"]
    assert set(end) == {"pct", "pairs"} and end["pct"] == dict(A=100., D=100., Discs=60.)
    assert end["pairs"]["disagree"]["both"] == end["pairs"]["disagree"]["total"] > 0
    assert end["pairs"]["all"]["both_clear"] == 112
    assert report["decision"]["arms"]["Dual"]["first_70"] == 500
    np.savez(tmp_path/"Dual"/"Discs_forecast_0.npz", pixels=movie(80))
    with pytest.raises(ValueError, match="Different archived"):
        B.tables(tmp_path)
