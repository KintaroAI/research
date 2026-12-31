"""F568. Cache geometry, deterministic ties, controlled shifts and decision tests."""
import numpy as np
import torch
import recsa_bands as age
from recsa_contstory import N,COUNT
import recsa_headcache_read as read


def fixtures():
    k = torch.randn(1,4,N,64,generator=torch.Generator().manual_seed(568))
    v = torch.zeros_like(k,dtype=torch.bfloat16)
    v[0,:,3,5] = 2
    v[0,:,5:7,2] = 4
    v[0,:,32:36,8] = -3
    at = torch.tensor([[0,1,6,12,31,32,15359,15360,15743]+[33]*(COUNT-9)])
    rot = age.rotations(N,'cpu')
    route = read.schedule(at)
    expected = 4224*4*64*6
    value = read.norm_offsets(v)
    assert value[0,0,:9].tolist()==[3,1,0,0,0,0,0,0,0]
    pack,sample = read.evidence(value,v,at,True)
    assert sample.shape==(4,8,32,64) and pack[0,0,0,0]==7
    for layer in range(4):
        slots = []
        for name in read.ARMS:
            bank = read.cache(k,v,layer,name,value)
            assert sum(x.element_size()*x.numel() for x in bank if x is not None)==expected+(
                0 if name in read.ARMS[:2] else 4*3840)
            keys,values,idx = read.load(bank,layer,name,route,rot)
            read.check_cache(k,v,bank,name,layer,at,idx)
            slots.append(idx)
            assert keys.shape==values.shape==(1,4,COUNT,8,64)
            torch.testing.assert_close(keys[0,0,0],age.rotate(k[0,0,idx[0,0,0]],*rot[:,idx[0,0,0]+N-256]))
            assert idx[0,0,8].tolist()==list(range(15736,15744))
        assert sorted(slots[0][0,:,0].flatten().tolist())==list(range(32))
        assert (slots[1][0,:,0]==slots[1][0,0,0]).all()
        assert slots[2][0,0,0,:2].tolist()==[3,5]
        assert slots[3][0,0,0,:2].tolist()==[1,7]
    return 4


def decisions():
    from recsa_headcache_score import assess,attribute,confidence
    ok = [.001,.0001]
    close = [-.001,-.0012]
    assert set(assess(.8,.8,ok,ok,ok,ok).values())=={'success'}
    assert assess(.8,.79,ok,ok,ok,close)==dict(retention='negative',safety='inconclusive')
    assert assess(.81,.8,close,ok,ok,[-.002,-.003])==dict(retention='inconclusive',safety='negative')
    assert attribute(ok,[.0005,.00001])=='success'
    assert attribute(ok,[.00049,.0002])=='negative'
    assert attribute([.00051,0],ok)=='inconclusive'
    assert confidence(np.repeat([[1.],[3.]],COUNT,1),np.array([[0,1],[1,0]]))==[2.]*3
    return 7


if __name__=='__main__':
    print('F568',fixtures(),'cache tests and',decisions(),'decision checks passed')
