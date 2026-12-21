"""Independent CPU audit of challenge outcomes, forecast phases and paired criteria."""
import json

import numpy as np
import pytest

import challenge_check as A


def test_contest_winners_before_swap_ties_and_elapsed_bin_edges():
    # Two updates and two verdicts in each interval. The challenger is never an incumbent.
    starts = np.array([0, 4968, 4969, 9968])
    origins = np.array([39, 4991, 4992, 9991])
    ids = np.tile(np.uint8([7, 3, 12, 1]), (4, 1))
    errors = np.float32([[1, 1, 2, 0], [3, 1, 2, 0], [1, 2, 3, 0], [1, 3, 2, 0]])
    active = ids[:, :3]
    stats = A.activity(10000, starts, active, origins, ids, errors, active, np.full(4, -1, np.int8))
    first, second = stats["bins"]
    assert first["updates"] == first["contests"] == second["updates"] == second["contests"] == 2
    assert first["wins"][3] == second["wins"][7] == 2
    assert stats["all"]["wins"][1] == 0 and stats["winner_changes"] == 1
    assert stats["longest_lead"] == dict(id=3, contests=2, start=48, end=5000)
    assert stats["longest_idle"] == dict(id=0, updates=4, first_update=1, last_update=4)
    assert stats["idle_by_id"][7] == 0
    assert stats["dominance"]["confirmed"] is None and stats["core"]["ids"] == [3, 7, 12]
    assert stats["entrants"]["entries"] == stats["entrants"]["max_run"] == 0


def test_stays_count_the_departure_win_and_exclude_reentry():
    # ID 4 wins twice before leaving, then three times on a second stay.
    # ID 5 enters at the final decision, with no opportunity to win.
    ids = np.uint8([[0, 1, 2, 4], [0, 1, 4, 2], [4, 0, 1, 2], [2, 0, 1, 4],
                    [2, 0, 4, 3], [4, 0, 2, 1], [4, 0, 2, 5]])
    after = np.vstack((ids[1:, :3], np.uint8([4, 0, 5])))
    swap = np.int8([2, -1, 0, 2, -1, -1, 2])
    winners = np.uint8([0, 4, 4, 2, 4, 4, 4])
    assert A.arrivals(ids, after, swap, winners) == dict(
        entries=3, observed=2, open=2, three_opportunities=1, won=2, three_in_row=1, max_run=3, wins=5)


def test_threshold_equality_reversals_and_reconfirmation():
    counts = np.array([[9, 1], [9, 1], [8, 2], [1, 9], [0, 10], [10, 0], [9, 1]])
    row = A.dominance(counts, np.full(7, 10), 90)
    assert row["onset"] == 0 and row["confirmed"] == 10000
    assert row["ids"] == row["end_ids"] == [0]
    assert row["reversals"] == 2
    assert [x["reversed_at"] for x in row["spells"]] == [15000, 30000, None]
    counts = np.array([[19, 20, 18], [20, 19, 20]])
    assert A.dominance(counts, np.full(2, 20), 95)["ids"] == [0, 1]


def test_catchup_first_sustained_and_never():
    ticks = [0, 1000, 5000, 10000]
    row = A.catchup(ticks, np.array([-.05, -.02, -.03, .08]))
    assert row["first"] == 1000 and row["sustained"] == 10000 and not row["stayed"]
    assert row["later_saves"] == 2
    row = A.catchup(ticks, np.full(4, -.0201))
    assert row["first"] is row["sustained"] is row["later_saves"] is None
    row = A.catchup(ticks, np.zeros(4))
    assert row["first"] == row["sustained"] == 0 and row["stayed"]


def test_matched_omissions_and_two_seeds_are_required():
    def groups(value):
        return {g: dict(accuracy=[0, value, 0]) for g in A.GROUPS}

    runs = {}
    for s in (1, 2):
        runs[f"Dense_s{s}"] = dict(mean=groups(.2))
        for arm in A.ARMS:
            values = {}
            for t in A.SAVES[420000]:
                value = .2
                if arm == "Warm":
                    value += .06 if t == 395000 else .03
                if arm == "Cold" and (s == 1 or t <= 60000):
                    value += .04
                values[str(t)] = groups(value)
            runs[f"{arm}_s{s}"] = dict(by_save=values)
    comparisons, checks = A.decisions(runs, 420000)
    assert checks == dict(early_Warm_vs_WarmRandom=True, early_Cold_vs_ColdRandom=True,
                          Warm_vs_WarmRandom=True, Cold_vs_ColdRandom=False)
    warm = comparisons["1"]["unseen"]["Warm"]
    assert warm["gain"] == pytest.approx(.035)
    np.testing.assert_allclose(warm["leave_one_out"], [.03]+[.036]*5)
    assert comparisons["2"]["catchup"]["Warm"]["unseen"]["sustained"] is None


@pytest.mark.parametrize("end", [60000, 420000])
def test_recount_every_save_leader_gap_and_selected_team(tmp_path, monkeypatch, end):
    teams = {str(t): [4, 8, 1] for t in A.SAVES[end]}
    called = []
    images = np.zeros((4, 6, 128, 3, 64, 64), np.uint8)

    def recount(path, clips):
        called.append(path.name)
        kind, tick = path.stem.split("_")
        value = .75 if kind == "leaders" else int(tick)/1.e6
        return dict(images=images), {g: dict(accuracy=[value]*3, joint=[value/2]*3) for g in A.GROUPS}

    monkeypatch.setattr(A.L, "recount", recount)
    for stop, saves in ((60000, A.EARLY), (420000, A.LATE)):
        if stop <= end:
            meta = dict(**A.EXAM, ticks=list(saves), run=tmp_path.name, base_sha256="base", leaders=[stop],
                        active={str(t): teams[str(t)] for t in saves}, starts=128, batch=768, movies=[])
            (tmp_path / f"verify_{stop}.json").write_text(json.dumps(meta))
    row, _ = A.forecasts(tmp_path, 2, end, [], "base", teams)
    assert len(called) == (12 if end == 60000 else 22)
    assert set(row["leaders"]) == {str(t) for t in A.SAVES if t <= end}
    assert row["mean"]["unseen"]["accuracy"][1] == pytest.approx((end-12500)/1.e6)
    assert row["leader_gap"]["60000"]["later"]["joint"][1] == pytest.approx(.345)
    if end > 60000:
        assert row["early_mean"]["first"]["accuracy"][1] == pytest.approx(.0475)
    teams["0"] = [8, 4, 1]
    with pytest.raises(ValueError, match="Forecast metadata"):
        A.forecasts(tmp_path, 2, end, [], "base", teams)
