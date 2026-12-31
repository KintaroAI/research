"""F516. Fixed apparent age and independent suffix isolation."""
import numpy as np
import torch
import test_recsa_relocate as old
from recsa_transferage import intervention,gate,prior


def fixtures():
    old.fixtures()
    q=np.array([16381]*3)
    src=np.array([345,9199,15869])
    new=intervention(q,src,'Group')
    far=intervention(q,src,'GroupOld')
    assert (new[:,1]==q-128).all() and (far[:,1]==src//8*8).all()
    np.testing.assert_array_equal(new[:,[0,2]],far[:,[0,2]])
    assert gate([[30,1],[40,1]],True,30)=='success'
    assert gate([[30,0],[40,1]],True,30)=='inconclusive'
    assert gate([[30,2],[40,1]],False,30)=='negative'


def qualify(model,a):
    fixtures()
    old.qualify(model,a)
    for c in ('Gap','Lead'):
        t=torch.as_tensor(a[c+'_q'][:2].repeat(2),device='cuda')
        x=torch.as_tensor(a[c+'_ids'][:2].reshape(4,-1).astype('i8'),device='cuda')
        alt=torch.where(torch.arange(16384,device='cuda')>t[:,None],(x+1)%10000,x)
        s=torch.as_tensor(a[c+'Group_address'][:2].repeat(2,axis=0),device='cuda')
        for l,r in zip(prior.deliver.forward(model,x,t,s),prior.deliver.forward(model,alt,t,s),strict=True):
            assert torch.equal(l,r)


if __name__=='__main__':
    fixtures()
    print('Placement, cutoff, fallback and identity tests passed')
