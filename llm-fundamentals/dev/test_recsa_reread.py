"""Synthetic F445 checks including edits moved into and out of context."""
import numpy as np
import recsa_splice as splice


def test():
    x = np.tile(np.arange(4096),(4,2,1))
    x[:,1,500] = 1
    q = np.array([3100,3200,3300,3400])
    centers = dict(Copy=np.array([500,476,524,525]),Wrong=np.full(4,800))
    splice.check(x,q,centers,True)
    rows = splice.inputs(x,q,centers,True)
    np.testing.assert_array_equal((rows['Copy'][:,0]!=rows['Copy'][:,1]).sum(1),[1,1,1,0])
    np.testing.assert_array_equal((rows['Single'][:,0]!=rows['Single'][:,1]).sum(1),[1,0,0,0])
    splice.examples()
    print('F445 splice checks passed')


if __name__=='__main__':
    test()
