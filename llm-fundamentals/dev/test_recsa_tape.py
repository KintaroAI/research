"""F567. Uninterrupted targets, displacement and circular sampling."""
import numpy as np
from recsa_tape_data import windows,START
from recsa_tape_score import TESTS,verdict,intervals
from recsa_tape import alternative
eq=np.testing.assert_array_equal


def tests():
    data=np.arange(50000)
    v=windows(data,32)
    eq(v[:,-512:].ravel(),data[START:START+32*512])
    address=np.zeros((32,16),int)
    for tag in ('Adjacent','Displaced'):
        x=alternative(v,np.full(32,512),address,tag)
        eq(x[:,-32:].ravel(),v[:,-512:].ravel())
        if tag=='Adjacent':
            eq(x[0],data[START-160:START+32])
        else:
            eq(x[0,:128],v[0,7808:7936])
    eq(intervals('Stories',{'gain':np.arange(64)})['gain'],[31.5]*3)
    for t in TESTS.values():
        d={k:[v]*3 for k,v in t.items()}
        assert verdict(d,t)=='success'
        for k,v in t.items():
            assert verdict(d|{k:[v-.1]*3},t)=='negative'
            assert verdict(d|{k:[v,-1.,v]},t)=='inconclusive'
    print('F567 window, control and decision fixtures passed')


if __name__=='__main__':
    tests()
