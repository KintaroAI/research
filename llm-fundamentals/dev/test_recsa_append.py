"""CPU boundary cases and uniform predictive distributions."""
import torch
import numpy as np
import recsa_append as task
from recsa_stream import Records,sizes


def test():
    task.identities()
    assert sizes(64)==[64] and sizes(65)==[65,9]
    assert sizes(513)==[513,65,9]
    cache = Records(1,4,4096,'cpu')
    assert cache.bytes()==(4096+512+64)*4*64*6
    assert cache.writes==[0,0,0]
    x = torch.zeros(1,256,4)
    z = task.moments(x,x,torch.zeros(1,256,dtype=torch.long))
    assert z['yes'].all() and np.all(z['kl']==0)
    np.testing.assert_allclose(z['loss'],2.)
    print('F456 boundary, memory and KL tests passed.')


if __name__=='__main__':
    test()
