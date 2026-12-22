import numpy as np
import pytest

from recover_inputs import END,JOIN,PAD,assemble
from recover_route import screen


def test_order_never_reuses_an_observation_or_exposes_padding():
    x = np.arange(31+END,dtype=np.int32)
    success = np.arange(END)%2==0
    order = np.arange(JOIN)[::-1]
    movie,log = assemble(x,success,order)
    np.testing.assert_array_equal(movie[:31],x[:31])
    np.testing.assert_array_equal(movie[31:31+JOIN],x[31:31+JOIN][::-1])
    np.testing.assert_array_equal(movie[31+JOIN:-PAD],x[31+JOIN:])
    np.testing.assert_array_equal(movie[-PAD:],np.full(PAD,x[-1]))
    np.testing.assert_array_equal(log["success"],success[log["order"]])
    invalid = order.copy()
    invalid[1] = invalid[0]
    with pytest.raises(AssertionError):
        assemble(x,success,invalid)


def test_screen_checks_whole_trigger_and_unrelated_earlier_writes():
    writes = np.full(END,3,np.uint8)
    events = np.zeros(END,bool)
    events[JOIN+31] = True
    with pytest.raises(ValueError):
        screen(dict(writes=writes,cede=events))
    events[:] = False
    events[JOIN+62] = True
    writes[JOIN+62:] = 0
    screen(dict(writes=writes,cede=events))
    writes[200:264] = 1
    with pytest.raises(ValueError):
        screen(dict(writes=writes,cede=events))
