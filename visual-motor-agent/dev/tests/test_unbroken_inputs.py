import numpy as np

import cross_data
from unbroken_inputs import A,D,actions,display


def test_balance_and_run_lengths():
    seen = []
    for i in range(16):
        phase,rules,pace = actions(i)
        assert 0<=phase<7
        starts = np.r_[0,np.flatnonzero(np.diff(rules))+1]
        seen.append((rules[0],pace[0]))
        np.testing.assert_array_equal(np.flatnonzero(np.diff(pace)),starts[1:]-1)
        for a,b in zip(starts,starts[1:]):
            assert 48<=b-a<=80 if pace[a]==0 else 8<=b-a<=16
    assert seen==[(A,0),(D,0),(A,1),(D,1)]*4


def test_board_never_resets_on_a_letter_change():
    b = np.arange(16,dtype=np.uint8)
    x,labels,pace,phase,actions = display(0,b)
    pages = [b]
    for k in actions:
        pages.append(np.roll(pages[-1],1) if k==A else cross_data.substitute(pages[-1],1))
    expected = cross_data.render(np.array(pages)).repeat(7,axis=0)[phase:phase+2500]
    np.testing.assert_array_equal(x,expected,strict=True)
    assert len(labels)==len(pace)==len(expected)
