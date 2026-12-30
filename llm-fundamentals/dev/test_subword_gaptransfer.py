"""F394. Check controls, marginalization and placement labels without a GPU."""
import numpy as np
import gaptransfer_probe as task


def main():
    task.test()
    z=np.arange(96,dtype=float).reshape(2,2,24)
    p=task.probabilities(z)
    assert p.shape==(2,2,24)
    np.testing.assert_allclose(p[0],p[1])
    q=np.zeros((2,2,24))
    q[:,1,17]=1.
    q[:,0,5]=q[:,1,5]=.9
    x=task.probabilities(q)
    assert (x.sum(1).argmax(1)==5).all()
    assert (x.sum(2).argmax(1)==1).all()
    print('Passed F394 mixture, class, permutation and decision controls')


if __name__=='__main__':
    assert __debug__
    main()
