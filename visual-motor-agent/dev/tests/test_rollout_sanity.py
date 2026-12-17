"""CPU-only checks for endpoint specificity and the archived score guard."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
import rollout_sanity as S


def test_specificity_ties_blank_and_white():
    truth = np.zeros((4, 4, 4), np.uint8)
    for i in range(4):
        truth[i, i] = 255
    partner = np.array([2, 3, 0, 1])
    exact = S.inspect(truth, truth, partner, 20, 200)
    assert exact["own"] == 1 and exact["rmse"] == 0 and exact["other_rmse"] > 0
    assert exact["unique"] == 4 and exact["spread"] == exact["true_spread"]
    assert exact["white"] == exact["true_white"] == .25
    wrong = S.inspect(truth[partner], truth, partner, 20, 200)
    assert wrong["own"] == 0 and wrong["other_rmse"] == 0
    collapsed = S.inspect(np.full_like(truth, 255), truth, partner, 20, 200)
    assert collapsed["own"] == .5 and collapsed["ties"] == 1
    assert collapsed["unique"] == 1 and collapsed["uniform"] == 4
    assert collapsed["spread"] == 0 and collapsed["max_white"] == 1 and collapsed["faint"] == 0
    faint = np.full_like(truth, 20)
    faint[:, 0] = 90  # Walls alone are below the midpoint for a paddle.
    assert S.inspect(faint, truth, partner, 20, 200)["faint"] == 4
    assert S.inspect(faint, truth, partner, 21, 94)["faint"] == 0
    with pytest.raises(ValueError, match="distinct"):
        S.inspect(truth, truth, np.arange(4), 20, 200)


def test_replay_checks_even_the_other_offsets(monkeypatch):
    frames = np.zeros((2, 5, 3, 3), np.uint8)
    frames[:, 2] = 7
    frames[:, 4] = 16
    monkeypatch.setattr(S.F, "forecast", lambda *args: (frames, None, None))
    sq = np.zeros((2, 5))
    selected = S.checked_images(None, None, None, None, frames, sq)
    np.testing.assert_array_equal(selected, frames[:, [2, 4]])
    sq[1, 0] = 1
    with pytest.raises(AssertionError, match="Endpoint differs"):
        S.checked_images(None, None, None, None, frames, sq)


@pytest.mark.parametrize("world,kind", [("discs", "watch"), ("court", "breakout")])
def test_cpu_records_and_independent_recount(tmp_path, monkeypatch, world, kind):
    exam = S.W.Exam(dict(kind=kind), seed=1001, copies=16, ticks=180, starts=range(63, 79))
    e, s = exam.regular()
    frames = exam.frames[e[:, None], s[:, None] + np.asarray(S.F.TICKS)]
    results = [S.W.read_things(exam, e, s+h-1, frames[:, i:i+1]) for i,h in enumerate(S.F.TICKS)]
    arrays = dict(e=e, s=s, ticks=S.F.TICKS, sq=np.zeros((len(e), 5)), kinds=results[0][2],
                  dist=np.concatenate([r[0] for r in results], axis=2),
                  found=np.concatenate([r[1] for r in results], axis=2))
    arm = "MaskQuadFirst"
    source, module, passes, cfg = S.R.settings(arm)
    base = tmp_path / "exams/work/MaskQuadFirst_s1_240000"
    meta = dict(run=source+"_s1", life=arm+"_s1", step=240000, module=module, passes=passes, model=cfg,
                training_seed=1, starts=256, batch=64, frames=S.E.fingerprint(exam),
                exam="work", seed=1001, ticks=list(S.F.TICKS))
    if world == "court":
        meta["domain"] = "court"
    S.F.save(base, arrays, meta)
    monkeypatch.setattr(S.F, "forecast", lambda *args: (frames, None, None))
    args = SimpleNamespace(out=tmp_path, step=240000, check=False)
    call = (args, world, tmp_path, arm, 1, "work", exam, None)
    rows = S.record(*call)
    assert [r["tick"] for r in rows] == [32, 100]
    assert all(r["rmse"] == 0 and r["other_rmse"] > 0 and r["own"] > .95 for r in rows)
    assert all(r["hit"] > r["other_hit"] for r in rows)
    args.check = True
    monkeypatch.setattr(S.F, "forecast", lambda *args: pytest.fail("Check tried to load a model"))
    assert S.record(*call) == rows
    meta["passes"] = 4
    S.F.save(base, arrays, meta)
    with pytest.raises(ValueError, match="differs"):
        S.record(*call)
