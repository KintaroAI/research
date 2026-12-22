"""Task 00274. Exercise the time alignment and signed decision boundaries."""
import json

import numpy as np
import pytest

import half_replay_scores as S
from recovery_scores import reading


def point(food=55., none=50., full=57., a=85., a_none=90., a_full=87.):
    return dict(HalfReplay=dict(A=a, Discs=food), QuarterLong=dict(A=a_none, Discs=none),
                Quarter=dict(A=a_full, Discs=full),
                vs_none_pp=dict(A=a-a_none, Discs=food-none), vs_full_pp=dict(A=a-a_full, Discs=food-full))


def curve():
    rows = {str(t): point() for t in S.A_TICKS}
    rows["0"] = rows["40000"] = point(60., 60., 60., 90., 90., 90.)
    rows["80000"] = point(50., 45.01, 52.)
    for tick in range(240000, 400001, 40000):
        rows[str(tick)] = point(60., 60., 60.)
    return rows


def test_boundary_passes_and_first_lead_excludes_rounded_values():
    result = S.decision(curve())
    assert result["worst_food_pct"] == 50. and result["minimum_a_pct"] == 85.
    assert result["first_below"] is None and result["first_a_below"] is None
    assert result["mean_6_10"] == 60. and result["mean_21_25"] == 55.
    assert result["first_lead"] == 120000
    assert result["vs_none_pp"] == dict(final_food=5., late_food=5., final_a=-5.)
    assert result["vs_full_pp"] == dict(final_food=-2., late_food=-2., final_a=-2.)
    assert all(result[k] for k in ("protective", "sustained", "added", "within_two", "replacement"))


def test_first_food_and_letter_breaches_are_independent_and_in_a_ticks():
    rows = curve()
    rows["80000"] = point(49.99, 48.)
    result = S.decision(rows)
    assert result["first_below"] == 80000 and result["first_a_below"] is None
    assert not result["protective"] and not result["replacement"]
    rows["160000"] = point(a=84.99)
    result = S.decision(rows)
    assert result["first_a_below"] == 160000 and result["first_below"] == 80000
    rows["80000"] = point()
    result = S.decision(rows)
    assert result["first_below"] is None and not result["protective"]
    rows = curve()
    rows["0"] = point(25., 25., 25., 70., 70., 70.)
    result = S.decision(rows)
    assert result["minimum_a_pct"] == 85. and result["worst_food_pct"] == 50.
    rows["400000"] = point(60.01)
    result = S.decision(rows)
    assert not result["sustained"] and result["protective"] and not result["replacement"]


@pytest.mark.parametrize("key", ["none", "full"])
def test_endpoint_and_late_means_both_matter(key):
    rows = curve()
    boundary = 50 if key == "none" else 57
    criterion = "added" if key == "none" else "within_two"
    rows["840000"] = point(**{key: boundary+.05})
    result = S.decision(rows)
    assert not result[criterion] and not result["replacement"]
    rows["840000"] = point(**{key: boundary-1})
    rows["1000000"] = point(**{key: boundary+.05})
    result = S.decision(rows)
    assert not result[criterion] and not result["replacement"]
    rows["1000000"] = point(**{"a_"+key: (90.01 if key == "none" else 87.01)})
    result = S.decision(rows)
    assert not result[criterion] and not result["replacement"]
    # Positive advantages larger than two points are allowed.
    rows["1000000"] = point(food=65., a=92.)
    assert S.decision(rows)["replacement"]


def test_target_pairs_count_the_same_half_arm_in_both_comparisons():
    def mask(*positions):
        return np.isin(np.arange(7), positions)

    ends = dict(QuarterLong=mask(3), HalfReplay=mask(1, 2, 3), Quarter=mask(1, 2, 5, 6))
    scores = S.paired(mask(0, 1, 3, 4, 6), ends)
    assert scores["hits"] == dict(QuarterLong=1, HalfReplay=3, Quarter=4)
    assert scores["from_fork"] == dict(QuarterLong=1, HalfReplay=2, Quarter=2)
    assert scores["vs_none"] == dict(both=1, half_only=2, control_only=0, neither=4)
    assert scores["vs_full"] == dict(both=2, half_only=1, control_only=2, neither=2)
    with pytest.raises(ValueError, match="hits"):
        S.paired(mask(0)[:4], ends)


def test_prefix_checks_all_frames_before_divergence(tmp_path, monkeypatch):
    half, none = tmp_path/"HalfReplay", tmp_path/"QuarterLong"
    frames = {test: np.zeros((*prefix, 8, 2, 2), np.uint8)
              for test, prefix in (("A", (7, 4)), ("Discs", (4,)))}
    frames["A"][:, :, 6] = 7
    frames["Discs"][:, 7] = 8
    old = {test: value.copy() for test, value in frames.items()}
    monkeypatch.setattr(S.N, "full", lambda folder, t, k: (old if folder == none else frames)[k])
    (tmp_path/"forecasts").mkdir()
    path = tmp_path/"forecasts"/"Quarter_01_pre.npz"
    values = dict(A=frames["A"][:, :, 6], Discs=frames["Discs"][:, 7],
                  A_video=frames["A"][:, 0], Discs_video=frames["Discs"][0])
    np.savez(path, **values)
    S.check_prefix(half, tmp_path, tmp_path)
    old["Discs"][2, 4] = 1
    with pytest.raises(AssertionError):
        S.check_prefix(half, tmp_path, tmp_path)
    old["Discs"][2, 4] = 0
    values["A_video"] = values["A_video"]+1
    np.savez(path, **values)
    with pytest.raises(AssertionError):
        S.check_prefix(half, tmp_path, tmp_path)


def test_tables_align_every_visit_and_archive_once(tmp_path, monkeypatch):
    def score(n):
        return reading(dict(total=14336, correct=7168), dict(food=dict(n=2048, held=n/2048, hits=n),
                                                             poison=dict(n=2048)))

    def arm(rows):
        return dict(checkpoints={str(t): dict(pct=r["pct"]) for t, r in rows.items()},
                    results=dict(A={f"forecast_{t}": dict(plus7=dict(external=r["A"])) for t, r in rows.items()},
                                 Discs={f"forecast_{t}": r["Discs"] for t, r in rows.items()}))

    def write(folder, value):
        folder.mkdir(exist_ok=True)
        (folder/"summary.json").write_text(json.dumps(value))

    elapsed = [0, *[40000*j+500*(j-1) for j in range(1, 26)]]
    assert elapsed[-1] == 1012000
    folder, none, replay = (tmp_path/k for k in ("HalfReplay", "none", "replay"))
    folder.mkdir()
    info = dict(arm="HalfReplay", saves=elapsed, tests=["A", "Discs"])
    (folder/"info.json").write_text(json.dumps(info))
    baseline = arm({j*40000: score(1024 if j < 2 else 512+j) for j in range(26)})
    half = arm({t: score(1024 if j < 2 else 1024+j) for j, t in enumerate(elapsed)})
    pre = {str(j): dict(pre=score(1024 if j == 1 else 1030+j)) for j in range(1, 26)}
    prior = dict(fork=score(1024), arms=dict(Quarter=dict(visits=pre)))
    write(none, dict(arms=dict(QuarterLong=baseline)))
    write(replay, prior)
    (replay/"forecasts").mkdir()
    np.savez(replay/"forecasts"/"Quarter_25_pre.npz", A=0, Discs=1055)

    def full(path, t, test):
        if test == "A":
            return np.empty((1, 1, 8))
        by_source = {(folder, 0): 1024, (folder, 1012000): 1049, (none/"QuarterLong", 1000000): 537}
        return np.full((1, 8), by_source[path, t])

    def masks(pages, images, controls):
        return dict(A=np.arange(14336) < 7168, Discs=np.arange(2048).reshape(1024, 2) < images.item())

    monkeypatch.setattr(S.N, "full", full)
    monkeypatch.setattr(S.N, "hits", masks)
    monkeypatch.setattr(S, "check_prefix", lambda *args: None)
    monkeypatch.setattr(S.C, "letters", lambda *args: (half["results"]["A"], {}))
    monkeypatch.setattr(S.C, "motion", lambda *args: half["results"]["Discs"])
    args = (tmp_path, none, replay)
    report = S.tables(*args)
    assert report == S.tables(*args) == json.loads((tmp_path/"summary.json").read_text())
    assert report["arms"]["HalfReplay"] == json.loads((folder/"scores.json").read_text())
    assert list(report["curve"]) == [str(j*40000) for j in range(26)]
    for j in range(2, 26):
        row = report["curve"][str(40000*j)]
        assert row["HalfReplay"]["Discs"] == (1024+j)*100/2048
        assert row["vs_none_pp"]["Discs"] == 25. and row["vs_full_pp"]["Discs"] == -600/2048
    result = report["decision"]
    assert result["first_lead"] == 80000 and result["replacement"]
    records = report["paired"]["Discs"]["recordings"]
    assert records["3001"]["vs_none"]["half_only"] == 487
    assert records["3002"]["vs_full"]["control_only"] == 6
    pre["1"]["pre"] = score(1023)
    write(replay, prior)
    with pytest.raises(ValueError, match="before replay"):
        S.tables(*args)
    info["saves"] = list(S.A_TICKS)
    (folder/"info.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="checkpoints"):
        S.tables(*args)
