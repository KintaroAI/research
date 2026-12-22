"""Task 00294. Keep the future and decision hidden until their respective reveals."""
from types import SimpleNamespace

import numpy as np
import pytest

import suffix_media as M


def sample():
    history = np.broadcast_to(np.arange(24,dtype=np.uint8)[:,None,None],(24,64,64))
    model = np.stack([history[:8]+31,history[:8]+64])
    return SimpleNamespace(name="A",row=384,selected=1,loss=np.array([[.05,.03],[.02,.01]]),
                           history=history,seen=model,truth=history[:8]+128,future=model+40)


def test_seen_frames_are_forecasts_of_the_observed_suffix():
    s = sample()
    for step in (-7,0,1,8):
        p = M.stage(s,step)
        for j,value in enumerate((23+step if step<=0 else 127+step,
                                   38+step if step<=0 else 70+step,
                                   71+step if step<=0 else 103+step)):
            left = 2*(163+317*j)-176
            assert (np.asarray(p.image.crop((left,508,left+352,860))) == value).all()
    with pytest.raises(ValueError,match="frame"):
        M.stage(s,-8)


def test_selection_and_outcome_do_not_appear_early():
    s = sample()
    changed = SimpleNamespace(**{**vars(s),"selected":0,"loss":s.loss[::-1],"truth":s.truth+15})
    assert M.stage(s,-1).image.tobytes() == M.stage(changed,-1).image.tobytes()
    changed.selected = s.selected
    assert M.stage(s,1,reveal=False).image.tobytes() == M.stage(changed,1,reveal=False).image.tobytes()
    assert M.stage(s,1).image.tobytes() != M.stage(changed,1).image.tobytes()
