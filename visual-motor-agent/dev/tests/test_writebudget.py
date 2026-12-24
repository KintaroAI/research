"""Task 00420. Isolate the write budget, phase windows and decision thresholds."""
import json
from unittest.mock import patch

import numpy as np
import pytest
import torch

import ratecontrol as R
import ratecontrol_eval as E
import writebudget as W
import writebudget_scores as S


def test_budget_changes_only_mask_for_identical_first_gradient():
    assert W.K == 3*R.K == 809760 and R.WIDTH == 2699200
    assert R.RATES["Random"] == 3e-5
    assert W.ARMS == ("Random", "Thirty", "Dense")
    assert len(R.SAVES) == 67 and R.SEED == 41801
    original = torch.arange(100, dtype=torch.float32)*.001
    g = original+1
    opts = []
    with torch.random.fork_rng(devices=[]):
        for k in (10, 30):
            opt = R.S.LocalAdam(original.clone())
            torch.manual_seed(R.SEED)
            mask, _, _ = R.S.selection("Random", original, g, k)
            opt.advance(g, mask)
            opts.append(opt)
    a, b = opts
    assert a.mask.sum() == 10 and b.mask.sum() == 30 and (a.mask & b.mask).sum() == 10
    for key in ("weights", "steps", "m", "v"):
        assert torch.equal(getattr(a, key)[a.mask], getattr(b, key)[a.mask])
    assert torch.equal(b.weights[~b.mask], original[~b.mask])
    assert int(b.steps.sum()) == 30


def test_original_default_custom_budget_and_invalid_budgets():
    def trainer(k):
        return R.S.Trainer(None, torch.nn.Linear(1, 1), torch.zeros(2), "Random", k=k)
    assert trainer(None).k == R.K
    assert trainer(W.K).k == W.K
    for mode, budget in (("Dense", W.K), ("Random", 0), ("Random", R.WIDTH)):
        with pytest.raises(ValueError, match="budget"):
            R.run(None, mode, None, None, None, None, random_k=budget)


def test_dispatch():
    with patch.object(W, "check_control", return_value=dict(device="3090", torch=str(torch.__version__),
                                                          cuda=torch.version.cuda)), \
         patch.object(W.torch.cuda, "get_device_name", return_value="3090"), \
         patch.object(W.torch.cuda, "stream"), patch.object(W.torch.cuda, "Stream"), \
         patch.object(R, "run") as run:
        W.train("archive", out="experiment")
        run.assert_called_once_with(arm="Random", name=W.ARM, random_k=W.K, out="experiment")


def test_eval_only_new_arm(tmp_path):
    folder = tmp_path/W.ARM
    folder.mkdir()
    for t in R.SAVES:
        (folder/f"state_{t}.json").write_text(json.dumps(dict(tick=t, steps=max(0, t-31),
                                                            weights=E.P1, mask=None)))
    assert list(E.checkpoints(tmp_path, False, (W.ARM,))) == [(folder, t) for t in R.SAVES]
    with patch.object(E.E, "weights", return_value="P1"):
        assert E.vector(folder, 0, (W.ARM,)) == "P1"
        with pytest.raises(ValueError):
            E.vector(folder, 0)


def samples():
    def counts():
        return {"counts": {k: {"hits": 0} for k in S.TOTALS}}
    return {str(t): {"Full": counts(), "Copy": counts()} for t in R.SAVES}


@pytest.mark.parametrize("mode", ("Full", "Copy"))
def test_crossing_counts_and_nonvisits(mode):
    rows = samples()
    rows["4000"][mode]["counts"]["ball"]["hits"] = 6
    for t in (4500, 6000, 60000, 120000, 1000000):
        rows[str(t)]["Full"]["counts"]["ball"]["hits"] = 107
    rows["12000"]["Full"]["counts"]["ball"]["hits"] = 106
    speed = S.acquisition(rows)
    assert speed["minimum_hits"] == 107 and speed["first"] == 6000
    assert speed["passed"] == [6000, 60000, 120000]
    assert speed["first_pair"] == [60000, 120000]
    empty = S.acquisition(samples())
    assert empty["first"] is None and empty["first_pair"] is None


def test_gaps_follow_each_exit_through_the_next_two_visits():
    rows = samples()
    for t in R.SAVES:
        for k in S.TOTALS:
            rows[str(t)]["Full"]["counts"][k]["hits"] = t//1000
    scores = S.between_visits(rows)
    for k, start in dict(food=980, poison=980, A=982, ball=984, paddle=984).items():
        row = scores[k]
        assert row["exits"] == [1000*(start+6*j) for j in range(3)]
        for phase, delta in (("practiced", 6), ("middle", 8), ("before", 10)):
            assert row[phase] == 100*(start+delta)/S.TOTALS[k]
        assert row["drop"] == pytest.approx(-400/S.TOTALS[k])


def test_compromise_requires_both_disc_types_and_joint_pass():
    def trial(gain=5., key="food", extra=3., change=-3., joint=True):
        def gaps():
            return dict(food=dict(before=60., drop=0.), poison=dict(before=65., drop=0.),
                        ball=dict(practiced=10.))
        old, new = gaps(), gaps()
        new["ball"]["practiced"] += gain
        new[key]["drop"] += extra
        new[key]["before"] += change
        return S.compare({W.ARM: dict(joint=joint)}, {"Random": old, W.ARM: new})["useful"]
    assert trial() and trial(extra=-4., change=4.)
    assert not trial(gain=4.99) and not trial(joint=False)
    for key in ("food", "poison"):
        assert not trial(key=key, extra=3.01)
        assert not trial(key=key, change=-3.01)


def test_exposure_and_adjacent_overlap(tmp_path, monkeypatch):
    monkeypatch.setattr(S.base, "END", 34)
    monkeypatch.setattr(S.base, "WIDTH", 10)
    monkeypatch.setattr(S, "K", 3)
    (tmp_path/"clocks").mkdir()
    np.savez(tmp_path/"clocks/34.npz", steps=np.array([3, 2, 2, 1, 1]+[0]*5, np.int32))
    np.savez(tmp_path/"trace.npz", overlap=np.array([0, 1, 2]))
    row = S.exposure(tmp_path)
    assert row["writes"] == 9 and row["consecutive_pct"] == 50 and row["unique"] == 5
    np.savez(tmp_path/"clocks/34.npz", steps=np.ones(10, np.int32))
    with pytest.raises(ValueError, match="counts"):
        S.exposure(tmp_path)
