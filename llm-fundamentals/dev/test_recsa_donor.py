"""F509. Whole paired blocks, disjoint windows and strict equivalence."""
import numpy as np
import recsa_banks as b


def fixtures():
    i = np.arange(112)
    eq = np.testing.assert_array_equal
    eq(b.DONORS[b.DONORS],i)
    eq(np.abs(b.WINDOWS-b.WINDOWS[b.DONORS]),np.full(112,14*65536))
    eq(b.WINDOWS[3::4],np.arange(2,30)*65536)
    eq(np.diff(b.WINDOWS),np.full(111,16384))
    x = np.arange(112)[:,None]
    eq(b.compare(x,True).flatten(),i[3::4])
    eq(b.compare(x,False).flatten(),i[i%4!=3])
    signal = np.ones((28,3,8))
    signal[14:] *= -1
    assert b.cluster(signal)==[0.,0.,0.]
    pass1 = [.002,.001,.004]
    assert b.decisions(pass1,pass1)==dict(utility='success',equivalent='negative')
    assert b.decisions(pass1,[.002,0.,.003])['utility']=='inconclusive'
    assert b.decisions(pass1,[.001,0.,.002])['equivalent']=='inconclusive'
    assert b.decisions(pass1,[.001,0.,.0011])['equivalent']=='success'
    assert b.decisions(pass1,[.001,0.,.0011])['utility']=='negative'


if __name__=='__main__':
    fixtures()
    print('Assignments, grouped intervals and decision boundaries passed')
