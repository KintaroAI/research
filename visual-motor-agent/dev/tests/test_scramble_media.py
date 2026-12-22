from types import SimpleNamespace

import numpy as np
import pytest

import scramble_media as M


def sample():
    r = {name:np.zeros(75,bool) for name in ("requests","rejected","isolated","cede")}
    r.update({name:np.full(75,-1.) for name in ("agreement","required","cosine")})
    r["requests"][11:] = True
    r["agreement"][[42,74]] = [.60,.90]
    r["required"][[42,74]] = .98
    r["cosine"][[42,74]] = .35
    r["rejected"][42] = True
    r["isolated"][74] = r["cede"][74] = True
    return r


def test_difference_starts_at_last_letter_and_avoids_unsigned_wrap():
    frames = np.zeros((34,2,2),np.uint8)
    frames[30] = 255
    frames[32,0,0] = 200
    np.testing.assert_array_equal(M.changes(frames),[255,50,50])


def test_consecutive_blocks_include_first_incoming_change_and_last_tick():
    q = M.blocks(sample(),np.arange(1,76))
    assert list(q)==[43,75] and not q[43].ok and q[75].ok
    assert q[43].change==(12+43)/2 and q[75].change==(44+75)/2


@pytest.mark.parametrize("field,i",[("requests",11),("rejected",42),("isolated",74),("cede",74)])
def test_invalid_log_rejected(field,i):
    r = sample()
    r[field][i] = False
    with pytest.raises(ValueError):
        M.blocks(r,np.zeros(75))


def test_tests_stop_after_the_first_accepted_block():
    r = sample()
    r["agreement"][42] = .99
    r["rejected"][42] = False
    r["isolated"][42] = r["cede"][42] = True
    with pytest.raises(ValueError):
        M.blocks(r,np.zeros(75))


def test_headline_distinguishes_release_from_no_release():
    a,b = SimpleNamespace(when=75),SimpleNamespace(when=43)
    d = SimpleNamespace(runs=(a,b))
    assert "32 ticks earlier" in M.headline(d)
    b.when = None
    assert "Only the ordered" in M.headline(d)
