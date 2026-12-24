"""Long-absence phase boundaries and measurement decisions (task 00421)."""
from unittest.mock import patch

import numpy as np
import pytest
import torch

import longabsence as L
import longabsence_scores as S
import ratecontrol_eval as E


def test_material_fresh_on_return_and_each_clip_kept_in_order():
    ids = np.arange(500)
    board = np.stack((ids*2, ids*2+1), axis=1)
    stream = L.arrange(board)
    assert stream.shape == (200, 2)
    assert (np.diff(stream, axis=1) == 1).all()
    recorded = stream[:, 0]//2
    assert len(set(recorded)) == 200
    assert np.array_equal(recorded % 3, np.repeat([1, 0, 2, 1], 50))
    assert np.array_equal(recorded[recorded % 3 == 1]//3, np.arange(100))
    assert np.array_equal(recorded[50:100]//3, np.arange(50))
    assert np.array_equal(recorded[100:150]//3, np.arange(50))
    with pytest.raises(ValueError):
        L.arrange(board[:250])


def test_schedule_and_controls():
    assert L.ARMS == ("Ordinary", "Slow", "Random", "Thirty")
    assert list(L.BUDGETS.values()) == [2699200, 2699200, 269920, 809760]
    assert list(L.RATES.values()) == [3e-5, 9.21758757463284e-6, 3e-5, 3e-5]
    assert tuple(sorted(set(L.SAVES))) == L.SAVES and len(L.SAVES) == 41
    assert L.SAVES[0] == 0 and L.SAVES[-1] == L.END == 400000
    assert L.AUDIT == tuple(v for t in (32, 100001, 200001, 300001, 400000) for v in (t-1, t))
    for t in (100000, 200000, 300000):
        assert {t+i for i in (0, 32, 100, 500, 1000, 2000, 4000)} <= set(L.SAVES)


def test_exact_eval_schedule(tmp_path):
    for arm in L.ARMS:
        (tmp_path/arm).mkdir()
        for t in L.SAVES:
            (tmp_path/arm/f"state_{t}.json").touch()
    actual = list(E.checkpoints(tmp_path, False, L.ARMS, L.SAVES))
    assert actual == [(tmp_path/x, t) for t in L.SAVES for x in L.ARMS]


def test_explicit_snapshot_schedule_avoids_default_saves(tmp_path):
    opt = L.base.S.LocalAdam(torch.zeros(16))
    opt.mask[:] = True
    for sub in ("optimizer", "clocks", "weights", "masks"):
        (tmp_path/sub).mkdir()
    for t in (32, 500, 2000):
        opt.steps.fill_(t-31)
        with patch.object(torch.cuda, "get_rng_state", return_value=torch.zeros(8, dtype=torch.uint8)):
            L.base.snapshot(tmp_path, t, opt, 16, saves=(500,), audit=(32,))
    assert {f.stem for f in (tmp_path/"optimizer").iterdir()} == {"32"}
    assert {f.stem for f in (tmp_path/"clocks").iterdir()} == {"500"}
    assert [f.stem for f in tmp_path.glob("state_*.json")] == ["state_500"]


def readings():
    def blank():
        return dict(pct=dict(A=90., food=60., poison=60., ball=0., paddle=80.),
                    counts={"ball": {"hits": 0}})
    return {str(t): {"Full": blank(), "Copy": blank()} for t in L.SAVES}


def test_first_loss_and_transient_recovery_separate_from_return():
    p = readings()
    for t, pct in [(100032, 85.), (100100, 84.), (100500, 80.), (101000, 60.),
                   (102000, 60.), (104000, 85.), (300000, 80.), (300032, 84.)]:
        p[str(t)]["Full"]["pct"]["A"] = pct
    x = S.letters(p)
    assert x["lost"] == 100100 and x["first10"] == 100500 and x["first30"] == 101000
    assert x["worst"] == 60 and x["worst_tick"] == 101000
    assert x["before"] == 80 and x["drop"] == 10 and x["retained"]
    assert x["recovered"] == 104000 and x["return_delay"] == 100


def test_missing_return_and_weak_baseline():
    p = readings()
    good = S.letters(p)
    assert good["retained"] and good["return_delay"] == 0
    assert good["first10"] is None and good["lost"] is None and good["recovered"] is None
    p["100000"]["Full"]["pct"]["A"] = 79.
    assert not S.letters(p)["retained"]
    p["100000"]["Full"]["pct"]["A"] = 96.
    for t in L.SAVES:
        if t > 100000:
            p[str(t)]["Full"]["pct"]["A"] = 85.
    x = S.letters(p)
    assert not x["retained"] and x["first10"] == 100032 and x["first30"] is None
    assert x["return_delay"] is None and x["recovered"] is None


@pytest.mark.parametrize("mode", ["Copy", "Full"])
def test_ball_acquisition_and_discs_drop(mode):
    p = readings()
    p["200000"][mode]["counts"]["ball"]["hits"] = 9
    p["300000"]["Full"]["counts"]["ball"]["hits"] = 109
    p["400000"]["Full"]["pct"].update(food=55., poison=54.99)
    scores = S.objects(p)
    assert not scores["ball"]["acquired"]
    assert scores["food"]["within_five"] and not scores["poison"]["within_five"]
    p["300000"]["Full"]["counts"]["ball"]["hits"] = 110
    assert S.objects(p)["ball"]["acquired"]
