"""Open reader, archived overlaps and task 00272 decision boundaries."""
import json

import numpy as np
import pytest

import cross_data
import recovery_scores as S


def point(a=90., food=60.):
    return {"pct": {"A": a, "Discs": food}}


def visits():
    return {str(j): {t: point() for t in ("pre", *S.AFTER)} for j in range(1, 26)}


def test_decline_first_recovery_and_later_relapse():
    data = visits()
    # First qualifying recovery can occur at any follow-up or never.
    for j, values in enumerate(((55, 58, 57, 57), (54, 57, 62, 62),
                                (53, 54, 55, 58), (52, 55, 55, 57.99)), start=1):
        for t, v in zip(S.AFTER, values):
            data[str(j)][t] = point(89., v)
    data["5"]["0"] = point(90., 55.01)
    result = S.summarize(data)
    rec = result["recovery"]
    assert rec["declines"] == [1, 2, 3, 4]
    assert rec["first"] == {"1": 500, "2": 2000, "3": 10000, "4": None}
    assert rec["counts"] == {"500": 1, "2000": 1, "10000": 1, "none": 1}
    assert rec["below_10000"] == [1, 4]
    assert rec["means"]["0"] == {"A": -1., "Discs": -6.5}
    assert result["means"]["0"]["A"] == -4/25
    assert result["means"]["0"]["Discs"] == pytest.approx(-30.99/25)
    assert result["visits"]["1"]["500"]["delta"] == {"A": -1., "Discs": -2.}
    empty = S.summarize(visits())["recovery"]
    assert not empty["declines"] and not empty["first"]
    assert empty["means"] is None and not any(empty["counts"].values())


def test_original_checks_exclude_new_times_and_post_replay_food():
    data = visits()
    data["1"]["pre"] = point(90., 50.)
    data["1"]["0"] = data["25"]["10000"] = point(20., 10.)
    data["6"]["0"] = data["25"]["0"] = point(85., 30.)
    for j in range(21, 26):
        data[str(j)]["pre"] = point(87., 55.)
    result = S.protection(point(), data)
    assert result["worst_food_pct"] == 50. and result["minimum_a_pct"] == 85.
    assert result["mean_6_10"] == 60. and result["mean_21_25"] == 55.
    assert result["final_food_pct"] == 55. and result["final_a_pct"] == 87.
    assert result["protective"] and result["sustained"]
    for visit in ("6", "25"):
        data[visit]["0"] = point(84.99, 60.)
        assert not S.protection(point(), data)["protective"]
        data[visit]["0"] = point()
    data["1"]["pre"] = point(90., 49.99)
    data["21"]["pre"] = point(90., 54.99)
    result = S.protection(point(), data)
    assert not result["protective"] and not result["sustained"]


def test_competitiveness_uses_four_one_sided_pre_visit_differences():
    arms = {name: {"visits": visits()} for name in S.ARMS}
    arms["Slow"]["visits"]["25"]["pre"] = point(100., 100.)
    q = arms["Quarter"]["visits"]
    q["25"]["pre"] = point(85., 55.)
    for j in range(21, 25):
        q[str(j)]["pre"] = point(90., 55.)
    result = S.decision(point(), arms)
    assert result["competitive"]
    assert set(result["quarter_minus_split_pp"].values()) == {-5.}
    assert set(result["absolute_pp"].values()) == {5.}
    q["25"]["pre"] = point(84.99, 55.)
    assert not S.decision(point(), arms)["competitive"]
    q["25"]["pre"] = point(99., 80.)
    assert S.decision(point(), arms)["competitive"]
    q["2"]["pre"] = point(90., 54.99)
    assert not S.decision(point(), arms)["competitive"]
    # Matched minima and last scores can hide a worse late mean.
    arms["Split"]["visits"]["2"]["pre"] = point(90., 40.)
    q["21"]["pre"] = point(90., 40.)
    q["25"]["pre"] = point()
    assert not S.decision(point(), arms)["competitive"]


def test_forecast_reads_exact_pages_and_original_motion_scores(tmp_path, monkeypatch):
    pages = cross_data.render(cross_data.exam("A")["future"][:, :, 6])
    images = np.zeros((1024, 64, 64), np.uint8)
    images[:, 1, 4] = 200
    motion = dict(food=dict(n=2048, hits=1024, held=.5, misses=17), poison=dict(n=2048, hits=123))

    def fake_motion(pixels):
        assert pixels.shape == (1024, 8, 64, 64)
        np.testing.assert_array_equal(pixels[:, 7], images)
        return motion

    monkeypatch.setattr(S.cross_discs, "score", fake_motion)
    controls = S.targets()["A"][1]
    path = tmp_path/"Quarter_01_pre.npz"
    np.savez(path, A=pages, Discs=images, A_video=pages[0], Discs_video=images[0])
    result = S.score(path, controls)
    assert result["pct"] == dict(A=100., Discs=50.)
    assert result["Discs"] == motion
    assert result["A"]["clear_correct"] == 14336 and result["A"]["frame_correct"] == 896
    assert result["A"]["previous"] == 0 and result["A"]["opposite"] == 987
    np.savez(path, A=pages[0], Discs=images)
    with pytest.raises(ValueError, match="pixels"):
        S.score(path, controls)
    np.savez(path, A=pages, Discs=images.astype(np.int16))
    with pytest.raises(ValueError, match="pixels"):
        S.score(path, controls)


def test_archived_continuation_and_repeated_table_checks(tmp_path, monkeypatch):
    def reading(tag):
        return S.reading(dict(total=14336, correct=7168, clear=tag),
                         dict(food=dict(n=2048, held=.5, misses=tag), poison=dict(n=2048)))

    def prior(saves):
        results = dict(A={}, Discs={})
        checkpoints = {}
        for tick, tag in saves.items():
            row = reading(tag)
            results["A"][f"forecast_{tick}"] = dict(plus7=dict(external=row["A"]))
            results["Discs"][f"forecast_{tick}"] = row["Discs"]
            checkpoints[str(tick)] = dict(pct=row["pct"])
        return dict(results=results, checkpoints=checkpoints)

    def write(name, value):
        folder = tmp_path/name
        folder.mkdir(parents=True, exist_ok=True)
        (folder/"summary.json").write_text(json.dumps(value))
        return folder

    early = {0: 0, 246000: 106, **{j*41000-1000: j for j in range(1, 7)}}
    late = {0: 106, 779000: 125, **{(j-6)*41000-1000: j for j in range(7, 26)}}
    slow = {k: v for k, v in late.items() if k in (0, 779000) or v % 5 == 0}
    small = write("small", dict(arms=dict(SmallReplay=prior(early))))
    dual = write("dual", dict(arms=dict(DualReplay=prior(early))))
    write("dual/diagnostic", {str(t): reading(early[t])["Discs"] for t in (0, 245000, 246000)})
    continuation = dict(arms=dict(Visits=prior(late), VisitSlow=prior(slow)))
    long = write("long", continuation)
    _, checks = S.references(small, dual, long)
    assert len(checks) == 41 and checks["Slow", 6, "pre"] == dict(Discs=reading(6)["Discs"])
    files = tmp_path/"forecasts"
    files.mkdir()
    for name in S.ARMS:
        for j in S.VISITS:
            for t in ("pre", *S.AFTER):
                (files/f"{name}_{j:02}_{t}.npz").touch()
    changed = set()

    def fake_score(path, controls):
        _, j, t = path.stem.split("_")
        tag = int(j)+(0 if t == "pre" else 100)
        return reading(tag+(path.stem in changed))

    monkeypatch.setattr(S, "score", fake_score)
    monkeypatch.setattr(S.cross_discs, "_recording", lambda seed: None)
    args = (tmp_path, small, dual, long)
    report = S.tables(*args)
    assert S.tables(*args) == report == json.loads((tmp_path/"summary.json").read_text())
    assert report["decision"]["competitive"]
    changed.add("Quarter_06_500")
    with pytest.raises(ValueError, match="Different archived"):
        S.tables(*args)
    changed.add("Slow_06_pre")
    with pytest.raises(ValueError, match="archived counts"):
        S.tables(*args)
    continuation["arms"]["Visits"]["results"]["Discs"]["forecast_0"]["food"]["misses"] += 1
    write("long", continuation)
    with pytest.raises(ValueError, match="visit-six boundary"):
        S.references(small, dual, long)
