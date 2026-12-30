"""F435 outcome boundaries, signed deltas and batching."""
import torch
import numpy as np
from recsa_length import verdict,interval,train


def tests():
    a = dict(all=400,short=2.,Gap4096=22,Lead4096=70)
    b = dict(all=360,short=2.03,Gap4096=32,Lead4096=80,Base=100)
    d = dict(tail=[.02,.01],Lead4096=[.15,.01],Gap4096=[.1,.01])
    assert verdict(a,b,d)==dict(local='success',gap='success')
    assert verdict(a,dict(b,all=359),d)['gap']=='negative'
    assert verdict(a,dict(b,Gap4096=31),d)['gap']=='negative'
    assert verdict(a,dict(b,Lead4096=79),d)==dict(local='negative',gap='negative')
    assert verdict(a,b,dict(d,Gap4096=[.1,0]))['gap']=='inconclusive'
    assert verdict(a,b,dict(d,tail=[.03,0]))['local']=='inconclusive'
    assert interval(np.ones(4))==[1,1,1]
    assert interval(np.arange(10))==interval(np.arange(10))
    for n in train.LENGTHS:
        x,y = train.inputs(torch.arange(4097),n)
        assert x.shape==(4096//n,n) and torch.equal(x+1,y)


if __name__=='__main__':
    tests()
    print('Threshold, bootstrap and boundary controls pass.')
