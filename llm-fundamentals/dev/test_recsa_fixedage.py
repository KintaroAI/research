"""F511. Direct softmax check for one supplied source at each virtual age."""
import torch
import numpy as np
import recsa_virtual as v


def fixtures():
    e = v.access
    n = 16384
    pos = torch.tensor([16382,16191])
    cue = torch.tensor([317,701])
    rot = e.age.rotations(n,'cpu')
    for age in v.AGES:
        for arm in ('TrueNear','WrongNear'):
            q,k,w = torch.zeros(3,2,1,n,64)
            with v.place(pos,age):
                origin,dest = e.places(cue,arm)
                assert torch.equal(dest,pos-age)
                assert torch.equal(origin,(cue//8*8)^(64 if 'Wrong' in arm else 0))
                for i in range(2):
                    q[i,0,pos[i],0] = 4
                    k[i,0,origin[i]+3,0] = 2
                    w[i,0,origin[i]+3,0] = 1
                y,prob = e.attend(q,k,w,rot,pos,cue,arm)
            for i,t in enumerate(pos.tolist()):
                mass = 513+t%128+128*(t//128-4).bit_count()
                special = np.exp(np.cos(age-3))
                np.testing.assert_allclose(y[i,0,0].item(),special/(mass-1+special),rtol=2e-6)
                np.testing.assert_allclose(prob[i,0,2].item(),1/(mass-1+special),rtol=2e-6)
    ok = [10,1,18]
    assert v.decision(128,ok,ok,56,70)==dict(access='success',retention='success')
    assert v.decision(128,ok,ok,55,70)['retention']=='negative'
    assert v.decision(128,ok,[10,0,12],56,70)['access']=='inconclusive'
    assert v.decision(384,ok,ok,178,200)['access']=='negative'
    assert v.decision(384,[30,2,44],[30,5,38],160,200)['access']=='success'
    assert v.interval(np.ones(128,dtype=int))==[128]*3
    assert v.strict(np.zeros((2,2,2))).sum()==0


if __name__=='__main__':
    fixtures()
    print('Virtual phases, exact prior, strict ties, separate access and retention passed')
