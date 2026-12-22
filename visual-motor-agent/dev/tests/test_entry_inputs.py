import numpy as np

from entry_inputs import B,SEED


def test_pulse_chronology_and_duration():
    board = np.arange(16,dtype=np.uint8)
    x,y,pace,a,rule = B.display(0,board,SEED)
    alt,t,rate,phase,other = B.display(0,board,SEED,True)
    i = 21*7-a
    assert phase==a and i>31
    assert np.flatnonzero(rule!=other).tolist()==[20]
    assert np.flatnonzero(t!=y).tolist()==list(range(i,i+7))
    assert (t[i:i+7]==B.D).all() and (rate[i:i+7]==B.RAPID).all()
    assert np.array_equal(alt[:i],x[:i]) and not np.array_equal(alt[i+7],x[i+7])


def test_default_draws_unchanged_and_transfer_is_fresh():
    assert B.actions(0,SEED)[0] in range(7)
    for a,b in zip(B.actions(0),B.actions(0,321)):
        np.testing.assert_array_equal(a,b)
    assert (B.actions(0)[1]!=B.actions(0,SEED)[1]).any()
