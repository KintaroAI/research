"""F564. Every possible offset and causal question schedule."""
import numpy as np
from recsa_phase_data import times,windows,methods,visible,eq
from recsa_phase_score import crop,decide,PRIMARY,GATE


def tests():
    ar=np.arange(384,512)
    y=np.tile(np.arange(16513),(128,1))
    k,q=windows(y,ar)
    starts=times(ar)
    eq(q[:,:,0],starts-32)
    eq(q[:,:,-1],starts-1)
    assert k.max()<starts.min()-32
    seq=starts[:,0,None]+np.arange(512)
    eq(crop(seq,ar-128),y[:,16257:16385])
    for j in range(16):
        bad=y.copy()
        bad[y>=starts[:,j,None]]=-1
        bank,z=windows(bad,ar)
        eq(z[:,:j+1],q[:,:j+1])
        eq(k,bank)
        a=visible(y,ar,96).reshape(128,4,-1)
        b=visible(bad,ar,96).reshape(128,4,-1)
        eq(a[:,:j//4+1],b[:,:j//4+1])
    rng=np.random.default_rng(564)
    f={s:rng.uniform(1,7,(8,128)) for s in ('Local32','Local512','Local96','Tree')}
    f.update({s:rng.uniform(1,7,(8,32)) for s in ('V96','V512')})
    out=methods(f)
    for k in ('History','Always','Equal'):
        assert ((out[k]-f['Local512']).mean(1)<.005).all()
    for lim in (PRIMARY,GATE):
        c={k:[v]*3 for k,v in lim.items()}
        assert decide(c,lim)=='success'
        for k,v in lim.items():
            assert decide(c|{k:[v-.1]*3},lim)=='negative'
            assert decide(c|{k:[v,-1,v]},lim)=='inconclusive'
    print('F564 timing, crops, sequence bounds and decisions passed')


if __name__=='__main__':
    tests()
