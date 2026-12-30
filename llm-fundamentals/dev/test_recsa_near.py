"""CPU checks of nearest allowed endpoints, spelling mask and choices."""
import numpy as np
import recsa_relevance as gate


def test():
    x = np.zeros((1,2,1024),int)
    x[0,:,800-np.array([55,56,511,512])] = 1
    x[0,1,744] = 2
    lex = dict(labels=np.array([0,1,2]+[0]*9997),complete=np.ones(10000,bool))
    pos,v,ends = gate.panel(x,[800],lex,True)
    np.testing.assert_array_equal(pos,[289,744])
    np.testing.assert_array_equal(ends,[0,2])
    assert v[0,23]==10000 and v[1,24]==10000
    gate.examples()
    print('F450 endpoint, tie, mask and decision controls passed.')


if __name__=='__main__':
    test()
