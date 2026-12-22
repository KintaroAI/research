"""Task 00346. Protect the example alignment and matched-treatment decisions."""
from types import SimpleNamespace

import numpy as np
import pytest

import distill_media as M


def test_eighth_update_clock_continues_after_discarded_run_and_skips():
    writes = np.array([2]*7+[3,0,1]+[2]*10)
    assert not np.any(M.B.state(M.B.ledger(writes,3),len(writes))==M.B.KEPT)
    np.testing.assert_equal(M.draw_ticks(writes),[11,19])


def test_preview_uses_real_current_targets_with_the_warm_tail():
    frames = np.broadcast_to(np.arange(100,dtype=np.uint8)[:,None,None],(100,64,64))
    shape = (8,32,64,64)
    raw = np.full(shape,101,np.uint8)
    roll = np.full(shape,102,np.uint8)
    times = np.arange(1,65,8)
    result = M.previews(frames,times,raw,roll)
    np.testing.assert_equal(result[0,0,:,0,0],np.arange(32))
    assert result[0,7,-1,0,0]==times[7]+30
    np.testing.assert_equal(result[1],raw)
    np.testing.assert_equal(result[2],roll)
    with pytest.raises(ValueError):
        M.previews(frames,times,raw[:,:24],roll)
    with pytest.raises(ValueError):
        M.previews(frames,times+32,raw,roll)


def test_pooled_rms_averages_squared_changes():
    assert M.pooled(np.array([0,4]))==pytest.approx(np.sqrt(8))
    for a in ([],[np.inf,2],[-1],[np.nan]):
        with pytest.raises(ValueError):
            M.pooled(np.array(a))


def test_roll_must_clear_both_comparisons_with_independent_guardrails():
    baseline = dict(Discs=55,A=85,poison=65)
    raw = dict(Discs=56,A=85,poison=65)
    roll = dict(Discs=57,A=84,poison=64)
    assert M.comparison(roll,baseline,2)==((2,-1,-1),True)
    assert M.comparison(roll,raw,1)==((1,-1,-1),True)
    for k in roll:
        weaker = {**roll,k:roll[k]-.001}
        assert not M.comparison(weaker,baseline,2)[1]
        assert not M.comparison(weaker,raw,1)[1]


@pytest.mark.parametrize("ticks",[M.R.SEEN,M.R.SAVES])
def test_movie_shows_all_eight_draws_and_reserves_late_claims_for_full_run(monkeypatch,ticks):
    monkeypatch.setattr(M,"playback",lambda d,i,f:(i,f))
    monkeypatch.setattr(M,"forecast",lambda d,t:t)
    for name in ("example","trajectory","outcome"):
        monkeypatch.setattr(M,name,lambda d,s=name:s)
    frames,holds = zip(*M.scenes(SimpleNamespace(ticks=ticks)))
    assert frames[1:257]==tuple((i,f) for i in range(8) for f in range(32))
    assert all(t in frames for t in (1000,2000,ticks[-1]))
    assert ("outcome" in frames)==(ticks==M.R.SAVES)
    assert sum(holds)<=55*M.FPS
