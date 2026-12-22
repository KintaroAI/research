from types import SimpleNamespace

import numpy as np
import pytest

import inherit_media as M


def test_first_confirmed_block_excludes_outgoing_updates():
    writes = np.full(6000,4,np.uint8)
    writes[:12] = 0
    writes[43:107] = 3
    writes[130:193] = 3
    totals = M.confirmed(writes)
    assert totals[100]==0 and totals[150]==32 and totals[6000]==32
    writes[42] = 3
    with pytest.raises(ValueError):
        M.confirmed(writes)


def test_first_crossing_does_not_imply_sustained_success():
    scores = {(t,""):{"Key":{"pct":{"DF":v}}} for t,v in ((0,3),(44,60),(64,40),(250,73))}
    assert M.crossing(scores,[0,44,64,250],"")==44
    assert M.crossing(scores,[0,64],"") is None


def test_contrasts_use_permanent_scores_in_the_planned_directions():
    runs = [SimpleNamespace(scores={(250,"permanent_"):{"Key":{"pct":{"DF":score}}}})
            for score in (76,83,71)]
    assert M.effects(runs)==(-7,12)


def test_video_covers_every_reading_and_initialization(monkeypatch):
    d = SimpleNamespace(ticks=M.SAVES)
    monkeypatch.setattr(M,"forecast",lambda d,t:t)
    for name in ("opening","trajectory","contrasts","outcome"):
        monkeypatch.setattr(M,name,lambda d,n=name:n)
    frames,durations = zip(*M.scenes(d))
    assert "opening" in frames
    assert tuple(i for i in frames if isinstance(i,int))==M.SAVES
    assert sum(durations)<55*M.FPS
