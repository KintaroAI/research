"""F445. A fixed-size read with and without a retrieved piece of text."""
import numpy as np
CENTER = 1024-32-25


def gather(ids,pos,offset):
    return np.take_along_axis(ids,(pos[:,None]+offset)[:,None,:],2)


def inputs(x,q,candidates,gap):
    recent = gather(x,q,np.arange(-1023,1))
    rows = dict(Recent=recent)
    for arm,a in candidates.items():
        assert (a>=24).all() and (a+24<=q-32).all()
        neighbors = gather(x,a,np.arange(-24,25))
        record = recent.copy()
        record[:,:,CENTER-24:CENTER+25] = neighbors
        rows[arm] = record
        if arm=='Copy':
            word = recent.copy()
            word[:,:,CENTER] = neighbors[:,:,24]
            rows['Single'] = word
    if gap:
        assert np.array_equal(recent[:,0],recent[:,1])
    for row in rows.values():
        np.testing.assert_array_equal(row[:,:,-32:],recent[:,:,-32:])
    return rows


def check(x,q,lookup,gap):
    rows = inputs(x,q,lookup,gap)
    broken = np.where(np.arange(x.shape[-1])<=q[:,None,None],x,0)
    pilot = inputs(broken,q,lookup,gap)
    for k,v in rows.items():
        np.testing.assert_array_equal(v,pilot[k])
        for i,pos in enumerate(q):
            want = x[i,:,pos-1023:pos+1].copy()
            if k!='Recent':
                ix = lookup['Copy' if k=='Single' else k][i]
                r = 0 if k=='Single' else 24
                want[:,967-r:968+r] = x[i,:,ix-r:ix+r+1]
            np.testing.assert_array_equal(v[i],want)


def judge(gap,lead,long):
    d = gap['change']
    x,y,z = [d[k] for k in ('Forced','Wrong','Single')]
    def status(point,bound):
        return 'negative' if not point else 'success' if bound else 'inconclusive'
    ok = (x[0]>=8 and y[0]>=10 and lead['Copy']['wins']*10>=lead['Forced']['wins']*9
          and long['change']['Forced'][0]>=0)
    return dict(copy=status(ok,min(x[1],y[1])>0),neighbors=status(z[0]>=5,z[1]>0))


def examples():
    gap = dict(change=dict(Forced=[8,1],Wrong=[10,2],Single=[5,0]))
    lead = dict(Copy=dict(wins=9),Forced=dict(wins=10))
    assert judge(gap,lead,gap)==dict(copy='success',neighbors='inconclusive')
    gap['change']['Wrong'][0] = 9
    assert judge(gap,lead,gap)['copy']=='negative'
