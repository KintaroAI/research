"""Endpoint identity, individual target matching and task 00273 decision boundaries."""
import json

import numpy as np
import pytest

import cross_data
import no_replay_scores as S


def point(food, replay, a=90., b=90.):
    return dict(QuarterLong=dict(A=a, Discs=food), Quarter=dict(A=b, Discs=replay),
                replay_gain_pp=dict(A=b-a, Discs=replay-food))


def test_margins_means_and_first_observations():
    curve = {str(t): point(60., 60.) for t in S.SAVES}
    curve["80000"] = point(50., 55., 85.)
    for tick in S.SAVES[-5:]:
        curve[str(tick)] = point(55., 60., 90., 85.)
    result = S.decision(curve, {}, {})
    assert result["protective"] and result["sustained"] and result["added"]
    assert result["worst_food_pct"] == 50. and result["minimum_a_pct"] == 85.
    assert result["mean_6_10"] == 60. and result["mean_21_25"] == 55.
    assert result["first_below"] is None and result["first_lead"] == 80000
    assert result["final_food_gain_pp"] == result["late_food_gain_pp"] == result["final_a_drop_pp"] == 5.
    curve["120000"] = point(49.99, 60.)
    result = S.decision(curve, {}, {})
    assert not result["protective"] and result["first_below"] == 120000
    curve["120000"] = point(50., 60., 84.99)
    result = S.decision(curve, {}, {})
    assert not result["protective"] and result["first_below"] is None
    curve["840000"] = point(54.99, 60.)
    assert not S.decision(curve, {}, {})["sustained"]
    curve["840000"] = point(55., 59.99)
    assert not S.decision(curve, {}, {})["added"]
    curve["840000"] = point(55., 61.)
    curve["1000000"] = point(55., 59.99)
    assert not S.decision(curve, {}, {})["added"]
    curve["1000000"] = point(55., 60., 90., 84.99)
    assert not S.decision(curve, {}, {})["added"]


def test_minimum_food_begins_at_first_scheduled_visit():
    curve = {str(t): point(60., 60.) for t in S.SAVES}
    curve["0"] = point(55., 55., 87., 87.)
    curve["200000"] = point(56., 56.)
    curve["240000"] = point(58., 58.)
    curve["400000"] = point(57., 57.)
    result = S.decision(curve, {}, {})
    assert result["worst_food_pct"] == 56. and result["minimum_a_pct"] == 87.
    assert result["mean_6_10"] == 59. and result["first_lead"] is None
    assert result["protective"] and result["sustained"] and not result["added"]


def test_pairing_tracks_both_quarter_methods_and_all_fork_intersections():
    def mask(*indices):
        return np.isin(np.arange(6), indices)

    ends = dict(QuarterLong=mask(0, 1, 4), Quarter=mask(0, 2, 3),
                Long=mask(1), Split=mask(1, 2, 3, 4))
    result = S.paired(mask(0, 1, 2, 4), ends)
    assert result == dict(total=6, fork=4, both=1, neither=1, replay_only=2, without_only=2,
                          hits=dict(QuarterLong=3, Quarter=3, Long=1, Split=4),
                          from_fork=dict(QuarterLong=3, Quarter=2, Long=1, Split=3))
    ends["Quarter"] = mask(0, 1)
    assert S.paired(mask(1), ends)["without_only"] == 1
    assert S.paired(mask(1), ends)["replay_only"] == 0
    with pytest.raises(ValueError, match="masks"):
        S.paired(mask(1).astype(int), ends)


def test_hit_masks_by_age_and_object(monkeypatch):
    pages = cross_data.exam("A")
    answers = pages["future"][:, :, 6].copy()
    answers[5, 12] = pages["history"][5, 12, -1]
    images = np.zeros((1024, 64, 64), np.uint8)
    images[15, 0, 1] = 1
    monkeypatch.setattr(S, "food_hits", lambda x: x[:, 0, :2].astype(bool))
    result = S.hits(cross_data.render(answers), images)
    assert result["A"].sum() == 14336-16 and not result["A"][5, 12].any()
    assert result["Discs"].sum() == 1 and result["Discs"][15, 1]
    with pytest.raises(ValueError, match="pixels"):
        S.hits(cross_data.render(answers), images[:, None])


def test_prefix_compares_pixels_even_when_scores_unchanged(tmp_path, monkeypatch):
    (tmp_path/"forecasts").mkdir()
    arrays = {k: np.zeros((*shape, 8, 2, 2), np.uint8) for k, shape in (("A", (7, 3)), ("Discs", (4,)))}
    arrays["A"][:, :, 6] = 7
    arrays["Discs"][:, 7] = 8
    prior = {k: x.copy() for k, x in arrays.items()}
    monkeypatch.setattr(S, "full", lambda folder, t, k: (prior if folder.name == "Quarter" else arrays)[k])
    raw = dict(A=arrays["A"][:, :, 6], Discs=arrays["Discs"][:, 7],
               A_video=arrays["A"][:, 0], Discs_video=arrays["Discs"][0])
    path = tmp_path/"forecasts"/"Quarter_01_pre.npz"
    np.savez(path, **raw)
    S.check_prefix(tmp_path, tmp_path, tmp_path)
    prior["A"][0, 0, 0] = 1
    with pytest.raises(AssertionError):
        S.check_prefix(tmp_path, tmp_path, tmp_path)
    prior["A"] = arrays["A"].copy()
    raw["Discs_video"] = raw["Discs_video"]+1
    np.savez(path, **raw)
    with pytest.raises(AssertionError):
        S.check_prefix(tmp_path, tmp_path, tmp_path)


def test_tables_reproduce_all_checkpoints_and_paired_recordings(tmp_path, monkeypatch):
    def score(n):
        return S.reading(dict(total=14336, correct=7168), dict(food=dict(n=2048, held=n/2048, hits=n),
                                                               poison=dict(n=2048)))

    def arm(scores):
        rows = {f"forecast_{t}": score(n) for t, n in scores.items()}
        return dict(checkpoints={str(t): dict(pct=score(n)["pct"]) for t, n in scores.items()},
                    results=dict(A={k: dict(plus7=dict(external=r["A"])) for k, r in rows.items()},
                                 Discs={k: r["Discs"] for k, r in rows.items()}))

    def save(folder, payload):
        folder.mkdir(exist_ok=True)
        (folder/"summary.json").write_text(json.dumps(payload))

    folder, quarter, long, recovery = (tmp_path/k for k in ("QuarterLong", "prior", "long", "replay"))
    folder.mkdir()
    info = dict(arm="QuarterLong", saves=S.SAVES, tests=S.TESTS)
    (folder/"info.json").write_text(json.dumps(info))
    trial = arm({t: 1024 if t <= 40000 else 512 for t in S.SAVES})
    save(quarter, dict(arms=dict(Quarter=trial)))
    save(long, dict(arms=dict(Long=arm({760000: 256}))))
    rows = {str(j): dict(pre=score(1024)) for j in range(1, 26)}
    replay = dict(fork=score(1024), arms=dict(Quarter=dict(visits=rows),
                                           Split=dict(visits={"25": dict(pre=score(768))})))
    save(recovery, replay)
    (recovery/"forecasts").mkdir()
    for name, n in (("Quarter", 1024), ("Split", 768)):
        np.savez(recovery/"forecasts"/f"{name}_25_pre.npz", A=0, Discs=n)

    def full(directory, t, test):
        if test == "A":
            return np.empty((1, 1, 8))
        assert (directory == long/"Long" and t == 760000) or (directory == folder and t in (0, 1000000))
        return np.full((1, 8), {0: 1024, 1000000: 512, 760000: 256}[t])

    def masks(pages, images, controls):
        return dict(A=np.arange(14336) < 7168, Discs=np.arange(2048).reshape(1024, 2) < images.item())

    monkeypatch.setattr(S, "full", full)
    monkeypatch.setattr(S, "hits", masks)
    monkeypatch.setattr(S, "check_prefix", lambda *args: None)
    monkeypatch.setattr(S.C, "letters", lambda *args: (trial["results"]["A"], {}))
    monkeypatch.setattr(S.C, "motion", lambda *args: trial["results"]["Discs"])
    args = (tmp_path, quarter, long, recovery)
    report = S.tables(*args)
    assert report == S.tables(*args) == json.loads((tmp_path/"summary.json").read_text())
    assert report["arms"]["QuarterLong"] == json.loads((folder/"scores.json").read_text())
    assert len(report["curve"]) == 26 and report["curve"]["40000"]["replay_gain_pp"]["Discs"] == 0.
    assert report["decision"]["first_below"] == report["decision"]["first_lead"] == 80000
    assert report["decision"]["added"] and report["decision"]["endpoint"]["Split"]["Discs"] == 37.5
    d = report["paired"]["Discs"]
    assert d["hits"] == d["from_fork"] == dict(QuarterLong=512, Long=256, Split=768, Quarter=1024)
    assert d["replay_only"] == d["recordings"]["3001"]["replay_only"] == 512
    assert d["recordings"]["1001"]["both"] == 512
    rows["1"]["pre"] = score(1023)
    save(recovery, replay)
    with pytest.raises(ValueError, match="before replay"):
        S.tables(*args)
