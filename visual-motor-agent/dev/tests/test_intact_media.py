from types import SimpleNamespace

import numpy as np
import pytest

import intact_media as M


def test_first_disagreement_is_by_time_then_row():
    before = np.zeros((4,896),np.uint8)
    after = before.copy()
    assert M.first(before,after) is None
    after[1,[834,244]] = 3
    after[2,12] = 3
    assert M.first(before,after)==(1,244)
    with pytest.raises(ValueError):
        M.first(before,after[1:])


@pytest.mark.parametrize("available",[True,False])
def test_movie_includes_the_first_difference_only_if_one_exists(available,monkeypatch):
    d = SimpleNamespace(arrival=None,example=1 if available else None)
    monkeypatch.setattr(M.G,"events",lambda a:([13,55],{55}))
    monkeypatch.setattr(M,"event",lambda d,i:i)
    for module,name in ((M,"changed"),(M,"compare"),(M.N,"board"),(M,"trajectory"),(M.N,"report")):
        monkeypatch.setattr(module,name,lambda *args,n=name:n)
    pages,holds = zip(*M.scenes(d))
    assert ("changed" in pages)==available
    assert holds[pages.index(55)]==M.FPS
