import json

import numpy as np
import pytest

import cursormean_scores as study


def test_primary_contrast_in_both_directions_and_comparisons():
    assert set(study.PAIRS) == {("Reward", "Mean"), ("Mean", "Reward"), ("Mean", "Slow"),
                                ("Mean", "Control")}
    assert study.PRIOR == ("Control", "Slow", "Reward")


def test_recompute_average_from_exposure_counts():
    valid = dict(base=52394, reduced=47606, mean_penalty=.571546)
    study.check_average(valid)
    for change in (dict(mean_penalty=.571547), dict(base=52393), dict(base=52395, reduced=47605)):
        with pytest.raises(ValueError, match="Mismatch"):
            study.check_average(valid | change)


def test_constant_mean_preserves_observed_loss_and_has_no_discounted_updates():
    loss = np.array([[0., 0.], [.5, .25], [1., .25], [0., 0.]], np.float32)
    penalty = np.full(4, .571546, np.float32)
    observed = np.array([[.1, .2, .3]]*4, np.float32)
    exposure, stats = study.constant_teacher(loss, penalty, observed, interval=2)
    assert exposure["base"] == 4 and exposure["mean_penalty"] == .571546
    assert exposure["reduced"] == exposure["triggers"] == 0
    for row in [stats["all"], *stats["intervals"]]:
        assert row["reduced"] == 0
        assert row["weighted"] == row["disagreement"] * float(penalty[0])
        assert row["observed"] == pytest.approx(.3)
    assert stats["all"]["disagreement"] == .5


@pytest.mark.parametrize("invalid", [
    np.array([.571546, .571546]),
    np.array([.571546, .1], np.float32),
    np.array([.571546, 1.], np.float32),
    np.array([.571545, .571547], np.float32),
])
def test_every_recorded_coefficient_must_match(invalid):
    with pytest.raises(AssertionError):
        study.constant_teacher(np.zeros((2, 2), np.float32), invalid,
                               np.zeros((2, 3), np.float32), interval=1)


def test_teachers_from_separate_archives_must_match_the_same_boards(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "verified", lambda root, files, path: root/path)
    old, out = tmp_path/"archive", tmp_path/"new"
    layouts = (np.arange(180), np.arange(360))
    arms = {"Control": {}}
    for root, names in ((old, ("Slow", "Reward")), (out, ("Mean",))):
        summary = {}
        for i, name in enumerate(names):
            folder = root/"teachers"/name
            folder.mkdir(parents=True)
            summary[name] = {}
            arms[name] = {}
            for tick in study.LATE:
                empty = np.ones((180, 2), np.uint8)
                wins = np.zeros(360, np.uint8)
                wins[:2] = 3
                wins[72:73+i] = 5
                np.savez(folder/f"{tick}.npz", starts=layouts[0], hit=empty)
                np.savez(folder/f"block_{tick}.npz", starts=layouts[1], hit=wins)
                summary[name][str(tick)] = dict(empty=180, obstacles=3+i, detours=1+i, pairs=1)
        (root/"teachers.json").write_text(json.dumps(summary))
    flags = study.read_teachers(out, old, {}, arms, layouts)
    assert set(flags) == {"SlowTeacher", "MeanTeacher", "RewardTeacher"}
    assert flags["RewardTeacher"][-1].sum() == 4
    assert arms["Mean"]["readout"]["100000"]["detours"] == 1
    assert "readout" not in arms["Control"]
    np.savez(folder/"block_100000.npz", starts=layouts[1][::-1], hit=wins)
    with pytest.raises(AssertionError):
        study.read_teachers(out, old, {}, arms, layouts)
