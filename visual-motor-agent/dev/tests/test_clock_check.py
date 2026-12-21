"""Task 00232. The audit must catch plausible dispatch and paired-comparison errors."""
import numpy as np
import pytest

import clock_check as C


def test_absolute_clock_and_wrong_draw(tmp_path):
    # The 500-tick episode boundary falls inside a period.
    clock = C.clock(60000, 1)
    np.testing.assert_array_equal(clock[[23, 499, 500, 511, 512]],
                                  [[7, 18], [10, 17], [10, 17], [10, 17], [4, 9]])
    times = (500*C.R.E + C.R.T)[:, None] + [0, 8, 16, 24]
    routes = np.stack([C.clock(8000, 1, r, 0)[times] for r in C.R.SEEDS])
    ids = routes[:, None].repeat(6, 1)
    gains = np.full(ids.shape, .5, np.float32)
    np.savez(tmp_path / "schedule_0.npz", ids=ids, gains=gains)
    C.schedule(tmp_path, 1, 0)
    # A different draw has correct times, persistence, equal gains and recoloring invariance.
    np.savez(tmp_path / "schedule_1.npz", ids=ids, gains=gains)
    with pytest.raises(AssertionError):
        C.schedule(tmp_path, 1, 1)


def test_growth_and_both_seed_thresholds():
    def score(value):
        return {g: dict(accuracy=[0., value, 0.]) for g in C.A.GROUPS}

    runs = {}
    for seed in (1, 2):
        runs[f"Dense_s{seed}"] = dict(mean=score(.125))
        for arm in ("Clock", *C.CONTROLS):
            late = .25 if arm == "Clock" else .375
            early = .125 if arm == "Clock" and seed == 2 else .25
            rows = {str(t): score(early if t <= 60000 else late) for t in C.SAVES[480000]}
            rows["20000"] = score(.25)
            runs[f"{arm}_s{seed}"] = C.readings(rows, 480000)
        runs[f"Clock_s{seed}"]["by_draw"] = {str(i): dict(mean=score(.25)) for i in C.DRAWS}
    comp, flags = C.decisions(runs, 480000)
    assert flags["primary"] and not flags["Clock_vs_Twenty"]
    assert flags["Clock_acquired"] and not flags["Clock_retained"]
    assert comp["2"]["growth"]["Clock"]["unseen"]["gain"] == .125
    assert comp["1"]["growth"]["Clock"]["unseen"]["gain"] == 0.
    # One weak seed invalidates a two-seed lead. Omitting the same save recovers it.
    runs["Twenty_s2"]["by_save"]["480000"] = score(0.)
    for t in C.LATE[-6:-1]:
        runs["Twenty_s2"]["by_save"][str(t)] = score(.3125)
    comp, flags = C.decisions(runs, 480000)
    assert not flags["primary"]
    assert comp["2"]["unseen"]["Twenty"]["leave_one_out"][-1] == -.0625
