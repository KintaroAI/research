"""Independent streaming cover, attention rows and paired decisions for F230."""
import numpy as np


def ranges(n, arm):
    roots = []
    for _ in range(n):
        width = 1
        while roots and roots[-1]==width:
            width += roots.pop()
        roots.append(width)
    if arm!='Roots':
        while len(roots)<n.bit_length():
            possible = [i for i,x in enumerate(roots) if x>1]
            i = possible[-1 if arm=='Recent' else 0]
            roots[i:i+1] = [roots[i]//2]*2
    return roots


def direct_row(z,prior,arm,i):
    """Recreate each group directly from past rows. Expand one vote per token."""
    n = max(0,i//128-prior)
    tmp = z[:i+1,:,1:].astype('float64')
    begin = 0
    for width in ranges(n,arm):
        clip = tmp[begin:begin+128*width]
        blocks = clip.reshape(128,width,*clip.shape[1:])
        blocks[:] = blocks.mean(1,keepdims=True)
        begin += width*128
    assert begin==n*128
    dots = np.einsum('hd,thd->th',z[i,:,0].astype(float),tmp[:,:,0])/np.sqrt(z.shape[-1])
    mass = np.exp(dots-dots.max(0))
    return np.einsum('th,thd->hd',mass/mass.sum(0),tmp[:,:,1]).reshape(-1)


def check(data):
    main = placement = True
    picks = np.random.default_rng(230).integers(0,32,(5000,32))
    for s in ('1461','1462'):
        rows = data['results'][s]
        loss = {a:np.array(r['text']['windows']) for a,r in rows.items()}
        for a,y in loss.items():
            assert y.shape==(32,) and np.isclose(y.mean(),rows[a]['text']['bpb'])
        main &= loss['Recent'].mean() <= loss['Fold128'].mean()+.005
        delta = loss['Old']-loss['Recent']
        placement &= delta.mean()>=.005 and np.quantile(delta[picks].mean(1),.025)>0
        for j,gap in enumerate(('medium','far')):
            wins = {}
            for a,r in rows.items():
                x = np.asarray(r['scores'])[128*j:128*(j+1)]
                wins[a] = (x[:,0,0]>x[:,0,1]) & (x[:,1,1]>x[:,1,0])
                assert int(wins[a].sum())==r[gap]['both']
                assert abs(r[gap]['correct_bits']+(x[:,0,0]+x[:,1,1]).mean()/2)<1e-8
            assert sum(wins['Dense'])>=80
            main &= 5*sum(wins['Recent'])>=4*sum(wins['Dense'])
            for a,items in wins.items():
                for ref in ['Dense','Fold128']:
                    compared = rows[a][gap]['vs'][ref]
                    assert compared['won']==int((items & ~wins[ref]).sum())
                    assert compared['lost']==int((~items & wins[ref]).sum())
    assert data['decision']==('success' if main else 'negative')
    assert data['placement']==bool(placement)
