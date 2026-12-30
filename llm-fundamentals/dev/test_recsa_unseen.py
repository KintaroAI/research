"""F452. Check both gates use their own keys and that the control moves weights."""
import numpy as np
import recsa_transfer as study


def test():
    v = np.full((4,2,2),-1.)
    d = dict(exact=np.array([0,2,4,6]),tree=np.array([1,3,5,7]),
             remote=np.arange(8)/10,local=np.array([.1,.2,.1]),ends=np.array([0,1,2,2,3]))
    flags = study.weight(d,'exact')
    assert flags[0]<0 and flags[1]==0 and flags[2]>100 and flags[3]>0
    out = study.combine(d,dict(Recent=v,Copy=v-2,Tree=v-2,Wrong=v))
    assert np.array_equal(out['Relative'][:2],out['Shift'][2:])
    assert (out['Bounded'][0]<out['Relative'][0]).all()
    np.testing.assert_allclose(out['WrongEqual'],v)
    study.examples()
    print('F452 fixed rule, control and decision checks passed.')


if __name__=='__main__':
    test()
