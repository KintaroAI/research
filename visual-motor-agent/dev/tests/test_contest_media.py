"""Task 00345. Preserve whole-block ownership and thresholds in the reader."""
from types import SimpleNamespace

import numpy as np
import pytest

import contest_media as M


def layout():
    groups = np.repeat(np.arange(1,9),2)
    mask = np.ones((4,len(groups)),bool)
    mask[0] = (groups>=4)&(groups<=6)
    mask[2] = groups<=3
    return groups,mask


def test_input_and_output_are_fixed_and_other_keys_keep_all_coordinates():
    result = M.summarize(*layout())
    np.testing.assert_equal(result[0],[0,0,0,0,1,1,1,0])
    np.testing.assert_equal(result[2],[0,1,1,1,0,0,0,0])
    assert result[[1,3]].all()


def test_partially_writable_or_shared_block_cannot_be_labeled_owned():
    groups,mask = layout()
    mask[0,0] = True
    with pytest.raises(ValueError):
        M.summarize(groups,mask)
    mask[0,1] = True
    with pytest.raises(ValueError):
        M.summarize(groups,mask)


def test_same_destination_uses_different_blocks_and_never_updates_on_pause():
    mask = M.summarize(*layout())
    np.testing.assert_equal(M.active(mask,2,2),mask[2])
    np.testing.assert_equal(M.active(mask,0,2),mask[0])
    assert not M.active(mask,2,3).any()
    assert not M.active(mask,M.REFUSED,3).any()
    with pytest.raises(ValueError):
        M.active(mask,1,2)


def test_ranked_needs_margin_against_both_controls_and_both_other_skills():
    control = dict(Discs=55,A=85,poison=65)
    ranked = dict(Discs=56,A=84,poison=64)
    assert M.wins([control,ranked,control])
    for key in ranked:
        harder = {**control,key:control[key]+.001}
        assert not M.wins([control,ranked,harder])
        assert not M.wins([harder,ranked,control])


def test_late_means_exclude_screen_but_worst_loss_includes_it():
    ticks = (0,500,24000,48000)
    run = SimpleNamespace(scores={t:dict(Key=dict(pct=dict(Discs=v,A=85,poison=63)))
                                 for t,v in zip(ticks,(60,51,56,58),strict=True)})
    assert M.means(run,ticks[:2])==(None,9)
    assert M.means(run,ticks)==(dict(Discs=57,A=85,poison=63),9)


def test_movie_shows_the_center_switch_and_separate_readings(monkeypatch):
    monkeypatch.setattr(M,"event",lambda d,t:t)
    monkeypatch.setattr(M,"forecast",lambda d,t:("forecast",t))
    for name in ("ownership","trajectory","outcome"):
        monkeypatch.setattr(M,name,lambda d,s=name:s)
    frames,holds = zip(*M.scenes(SimpleNamespace(ticks=M.R.SAVES)))
    assert all(t in frames for t in (1,64,1000,1001,1070))
    assert all(("forecast",t) in frames for t in (1000,2000,48000))
    assert sum(holds)<=55*M.FPS
