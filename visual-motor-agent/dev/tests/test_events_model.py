"""Task 00301. Verify time normalization, recurrence and the unstaged fallback."""
import numpy as np
import pytest

from events_model import compose, display, normalize
from midpoint_model import pages
import cross_data


def test_normalized_windows_match_across_periods_and_ages():
    for rule in ("A","D"):
        canonical = cross_data.render(pages(rule,7)[0][3,:1])
        for d in (5,7,9):
            x = cross_data.render(pages(rule,d)[0][:,0])
            normalized,_,period,age,changes = normalize(x)
            n = 5 if d==9 else d
            np.testing.assert_array_equal(normalized[:n],np.repeat(canonical,n,0))
            np.testing.assert_array_equal(normalized[n:],x[n:])
            assert period.tolist()==[d]*n+[0]*(d-n)
            np.testing.assert_array_equal(age[:n],np.arange(n))
            expected = (np.arange(n)[:,None]+np.arange(1,9))//d
            np.testing.assert_array_equal(changes[:n],expected)


def test_two_changes_never_get_an_actual_next_board():
    x = np.zeros((2,24,64,64),np.uint8)
    x[0] = np.repeat(np.arange(5),[5,5,5,5,4])[:,None,None]
    _,obs,d,_,jumps = normalize(x)
    y = np.broadcast_to(np.arange(11,19)[None,:,None,None],(2,8,64,64))
    z = np.full((2,64,64),91,np.uint8)
    hold,roll = compose(x[:,-1],y,z,jumps,d>0)
    assert hold[0,:,0,0].tolist()==[4]+[17]*7
    assert roll[0,:,0,0].tolist()==[4]+[17]*5+[91,91]
    np.testing.assert_array_equal(hold[1],y[1])
    np.testing.assert_array_equal(roll[1],y[1])
    with pytest.raises(ValueError):
        display(obs[:,:3])
