"""F515. Suffix edits, unchanged source selections and fixed virtual age."""
import numpy as np
import torch
import recsa_deliver as read
from relocate_results import gate


def fixtures():
    assert gate([[1,1,3]],True,1)=='success'
    assert gate([[1,0,2]],True,1)=='inconclusive'
    assert gate([[0,0,1]],True,1)=='negative'
    assert gate([[3,2,5]],False,1)=='negative'
    q = np.array([16382,16382])
    slots = read.address(q,np.array([15743,15744]))
    assert slots[0,2]>=0 and slots[1,2]==-1
    slots[:,1] = q-128
    assert np.all(slots[:,1]+7<q)


def qualify(model,a,b):
    fixtures()
    for c in read.CASES:
        for m in read.ARMS:
            label = c+m+'_address'
            s,virtual,slot = a[label].T
            np.testing.assert_array_equal(s,b[label][:,0])
            np.testing.assert_array_equal(slot,b[label][:,2])
            np.testing.assert_array_equal(virtual,s if m=='GroupOld' else a[c+'_q']-128)
        pos = torch.as_tensor(a[c+'_q'][:2].repeat(2),device='cuda')
        x = torch.tensor(a[c+'_ids'][:2].reshape(4,-1).astype('i8'),device='cuda')
        addr = torch.as_tensor(a[c+'Group_address'][:2].repeat(2,0),device='cuda')
        y = torch.where(torch.arange(read.N,device='cuda')[None]>pos[:,None],(x+92)%10000,x)
        z,w = read.forward(model,x,pos,addr)
        f,g = read.forward(model,y,pos,addr)
        assert torch.equal(z,f) and torch.equal(w,g) and torch.isfinite(z).all()


if __name__=='__main__':
    fixtures()
    print('Checked eligibility and strict age decision thresholds')
