"""F506. Independent direct means by chronological range and literal causal controls."""
import torch
import numpy as np
import recsa_bands as clock
from recsa_aging import decision


def literal(q,k,v,t,arm):
    # Construct a prefix by merging adjacent equal sized nodes after each arrival.
    lo = max(0,(t//128-int(arm[-1]))*128)
    ranges = []
    for i in range(0,lo,128):
        size = 128
        while ranges and ranges[-1][1]==size:
            i,_ = ranges.pop()
            size *= 2
        ranges.append((i,size))
    keys,values,weights = [k[lo:t+1]],[v[lo:t+1]],[torch.ones(t-lo+1)]
    if not arm.startswith('Local'):
        for start,width in ranges:
            vec = k[start:start+width].view(16,-1,64).mean(1)
            if not arm.startswith('Local'):
                center = torch.arange(16)*width/16+start+(width/16-1)*.5
                shift = (128*(t//128)-3840-center).clamp_min(0.)
                freq = torch.pow(10.,-torch.arange(32)/8)
                phase = torch.polar(torch.ones(16,32),shift[:,None]*freq)
                vector = torch.complex(vec[:,:32],vec[:,32:])*phase
                vec = torch.cat([vector.real,vector.imag],1)
            keys.append(vec)
            values.append(v[start:start+width].view(16,-1,64).mean(1))
            scale = min(3840/lo,1) if arm.startswith('Both') else 128/width
            weights.append(torch.full((16,),scale*width/16))
    score = (torch.cat(keys)@q[t])/8+torch.cat(weights).log()
    return score.softmax(0)@torch.cat(values)


def fixtures():
    for size,h in [(n,h) for n in (16384,65536) for h in (1,4)]:
        records = clock.layout(size,h)
        for j,r in enumerate(records):
            r = r[r[:,1]>0]
            assert len(r)==16*max(0,j-h).bit_count()
            assert (np.cumsum(r[:,1])-r[:,1]==r[:,0]).all()
            assert r[:,1].sum()==max(0,j-h)*128
            assert np.all(r[:,0]%r[:,1]==0)
    torch.manual_seed(5051)
    n = 8192
    q,k,v = torch.randn(3,1,1,n,64)
    for arm in clock.ARMS:
        y = clock.mixture(q,k,v,arm)
        for t in (0,127,128,255,256,871,511,512,639,640,641,3967,4096,4303,7903,8191):
            ref = literal(q[0,0],k[0,0],v[0,0],t,arm)
            torch.testing.assert_close(y[0,0,t],ref,atol=3.e-6,rtol=3.e-5)
        ka = k.clone()
        ka[:,:,6034:] *= -8
        assert torch.equal(y[:,:,:6034],clock.mixture(q,ka,v,arm)[:,:,:6034])
    assert decision([.03,.01,.06],[0,-.01,.029],9,10)=='success'
    assert decision([.03,.01,.06],[0,-.01,.029],8,10)=='negative'
    assert decision([.03,0,.06],[0,-.01,.029],9,10)=='inconclusive'
    assert decision([.029,.01,.06],[0,-.01,.029],9,10)=='negative'
    assert decision([.03,.01,.06],[0,-.01,.03],9,10)=='inconclusive'


if __name__=='__main__':
    fixtures()
    print('Availability, coverage, direct sums, suffix edits and decisions passed')
