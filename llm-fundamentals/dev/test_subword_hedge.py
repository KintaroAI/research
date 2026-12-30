"""F391. Check the posterior with an explicit two-step example."""
import numpy as np
import hedge_probe as task


def main():
    task.controls()
    a=np.array([[1.,1.],[1.,1.]])
    b=np.array([[3.,1.],[3.,1.]])
    z,w=task.mix(a,b,np.array([True,False]),'Update')
    np.testing.assert_allclose(w,[[.5,.2],[0,0]])
    np.testing.assert_allclose(z,[[-np.log2(.3125),1],[1,1]])
    print('Passed probability, tie, reset, future perturbation and decision tests')


if __name__=='__main__':
    assert __debug__
    main()
