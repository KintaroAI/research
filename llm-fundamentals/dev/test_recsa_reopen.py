"""F510. Independent literal forward sums and checks for strict decisions."""
import numpy as np
import torch
import recsa_expose as e


def rotate(k,angles):
    phase = torch.polar(torch.ones_like(angles),angles)
    z = torch.complex(*k.chunk(2,-1))*phase
    return torch.cat((z.real,z.imag),-1)


def literal(q,k,v,t,cue,name):
    # Rebuild the binary frontier incrementally, then use direct chronological sums.
    lo = t//128*128-512
    ranges = []
    for start in range(0,lo,128):
        size = 128
        while ranges and ranges[-1][1]==size:
            start,_ = ranges.pop()
            size *= 2
        ranges.append((start,size))
    freq = 10000.**(-torch.arange(32)/32)
    rotated = rotate(k,torch.arange(len(k))[:,None]*freq)
    query = rotate(q[t],t*freq)
    keys,values = [rotated[lo:t+1]],[v[lo:t+1]]
    priors = [torch.ones(t-lo+1)]
    width = 0
    for start,size in ranges:
        for i in range(start,start+size,size//16):
            j = i+size//16
            if i<=cue<j:
                assert j-i==512 and width==0
                width = j-i
                continue
            center = (i+j-1)*.5
            shift = max(0,t//128*128-center-3840)
            keys.append(rotate(rotated[i:j].mean(0),shift*freq)[None])
            values.append(v[i:j].mean(0)[None])
            priors.append(torch.tensor([8.]))
    assert width==512
    origin = cue-cue%8
    alt = origin+(64 if origin%128<64 else -64)
    source = alt if 'Wrong' in name else origin
    virt = origin+(16384-1024 if 'Near' in name else 0)
    keys.append(rotate(k[source:source+8],torch.arange(virt,virt+8)[:,None]*freq))
    values.append(v[source:source+8])
    priors.append(torch.ones(8))
    prior = torch.cat(priors)
    assert prior.sum()==t-lo+1+len(ranges)*128
    probs = (torch.cat(keys)@query/8 + prior.log()).softmax(0)
    return probs@torch.cat(values),probs[-8:]


def fixtures():
    torch.manual_seed(5101)
    n = 16384
    q,k,v = torch.randn(3,2,2,n,64)
    rot = e.age.rotations(n,'cpu')
    pos = torch.tensor([16382,16003])
    cue = torch.tensor([513,333])
    for arm in e.ARMS:
        got,attn = e.attend(q,k,v,rot,pos,cue,arm)
        for b in range(2):
            for h in range(2):
                args = [x[b,h] for x in (q,k,v)]
                ref,p = literal(*args,int(pos[b]),int(cue[b]),arm)
                torch.testing.assert_close(got[b,h],ref,rtol=3.e-5,atol=4.e-6)
                torch.testing.assert_close(attn[b,h],p,rtol=3.e-5,atol=4.e-6)
        _,prob = e.attend(q,0*k,v,rot,pos,cue,arm)
        for i,t in enumerate(pos.tolist()):
            mass = 513+t%128+128*(t//128-4).bit_count()
            torch.testing.assert_close(prob[i],torch.full((2,8),1/mass),rtol=1.e-6,atol=1.e-8)
    anchor = [10,1,12]
    assert e.judge(anchor,anchor)=='success'
    assert e.judge(anchor,[9,1,13])=='negative'
    assert e.judge(anchor,[10,0,14])=='inconclusive'
    assert e.judge(anchor,[1,1,2],True)=='success'
    assert e.judge(anchor,[0,0,1],True)=='negative'
    assert e.interval(np.ones(128,dtype=int))==[128]*3
    a = dict(cue=np.array([7,0]),tgt=np.array([[0,1],[2,3]]))
    for name in ('Age4',*e.ARMS):
        a[name+'_scores'] = np.array([[[0,-1],[-1,0]],[[0,0],[-1,0]]])
        a[name+'_first'] = a['tgt']
        a[name+'_attention'] = np.ones((2,2,4,4,8))*.05
    assert e.summary(a)['results']['TrueNear']['pairs']==1


if __name__=='__main__':
    fixtures()
    print('Literal attention, rotary slots, multiplicity, positive controls and decision gates passed')
