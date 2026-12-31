"""F505. Independent direct means by chronological range and literal causal controls."""
import torch
import numpy as np
import recsa_clock as clock
from recsa_clockscores import verdict


def literal(q,k,v,t,arm):
    # Construct a prefix by merging adjacent equal sized nodes after each arrival.
    lo = max(0,(t//128-1)*128)
    ranges = []
    for i in range(0,lo,128):
        size = 128
        while ranges and ranges[-1][1]==size:
            i,_ = ranges.pop()
            size *= 2
        ranges.append((i,size))
    keys,values,weights = [k[lo:t+1]],[v[lo:t+1]],[torch.ones(t-lo+1)]
    if arm!='Local':
        for start,width in ranges:
            vec = k[start:start+width].view(16,-1,64).mean(1)
            if arm in ('Bound','Both'):
                center = torch.arange(16)*width/16+start+(width/16-1)*.5
                shift = (128*(t//128)-3840-center).clamp_min(0.)
                freq = torch.pow(10.,-torch.arange(32)/8)
                phase = torch.polar(torch.ones(16,32),shift[:,None]*freq)
                vector = torch.complex(vec[:,:32],vec[:,32:])*phase
                vec = torch.cat([vector.real,vector.imag],1)
            keys.append(vec)
            values.append(v[start:start+width].view(16,-1,64).mean(1))
            scale = min(3840/lo,1) if arm in ('Cap','Both') else 1
            weights.append(torch.full((16,),scale*width/16))
    score = (torch.cat(keys)@q[t])/8+torch.cat(weights).log()
    return score.softmax(0)@torch.cat(values)


def fixtures():
    for size in (16384,65536):
        records = clock.layout(size)
        for j,r in enumerate(records):
            r = r[r[:,1]>0]
            assert len(r)==16*max(0,j-1).bit_count()
            assert (np.cumsum(r[:,1])-r[:,1]==r[:,0]).all()
            assert r[:,1].sum()==max(0,j-1)*128
            assert np.all(r[:,0]%r[:,1]==0)
    torch.manual_seed(5051)
    n = 8192
    q,k,v = torch.randn(3,1,1,n,64)
    for arm in clock.ARMS:
        y = clock.mixture(q,k,v,arm)
        for t in (0,127,128,255,256,871,3967,4096,4303,7903,8191):
            ref = literal(q[0,0],k[0,0],v[0,0],t,arm)
            torch.testing.assert_close(y[0,0,t],ref,atol=3.e-6,rtol=3.e-5)
        ka = k.clone()
        ka[:,:,6034:] *= -8
        assert torch.equal(y[:,:,:6034],clock.mixture(q,ka,v,arm)[:,:,:6034])
    avg = clock.mixture(q,0*k,v,'Bound')
    exact = (v.double().cumsum(-2)/torch.arange(1,n+1)[:,None]).float()
    torch.testing.assert_close(avg,exact,atol=1e-6,rtol=1e-5)
    def test(count=71,cost=.020,err=.003,gain=5):
        return verdict({'Lead':dict(same=count,gain=[gain,1,9]),'Gap':dict(pairs=5,gain=[5,0,7]),
                        '16384':dict(extra=[.015,0,cost],error=[.001,0,err],local=[0,-.01,.005])},78)
    assert test()==dict(preserve='success',utility='success',distance='inconclusive')
    assert test(70)['preserve']=='negative'
    assert test(cost=.03)['preserve']=='inconclusive'
    assert test(err=.005)['preserve']=='inconclusive'
    assert test(gain=4)['utility']=='negative'


if __name__=='__main__':
    fixtures()
    print('Coverage, literal attention, repeated groups, suffix isolation and threshold fixtures passed')
