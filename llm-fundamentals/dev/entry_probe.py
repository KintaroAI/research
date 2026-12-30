"""F347. Post-routing evaluation. Each query keeps all six placements together."""
import numpy as np

import beam_probe
import breadth_probe
import entry_beam as beam

ORDERS=np.array([beam.OFFSETS.index((o+128)%256) for o in beam.OFFSETS])


def group(offset,ids):
    return np.searchsorted(beam.ENDS,(ids-offset*384)%98304,side='right')


def placements():
    index=np.arange(98304)
    all_late=np.zeros(98304,bool)
    for i,offset in enumerate(beam.OFFSETS):
        ids=beam.placement(offset)
        np.testing.assert_array_equal(np.sort(ids),index)
        late=group(offset,index)>=3
        assert late.sum()==12288 and not np.any(late&all_late)
        all_late|=late
        assert np.all(group(beam.OFFSETS[ORDERS[i]],index[late])==0)
    assert all_late.sum()==6*12288


def exact(q,bank):
    batch=np.zeros((len(q),256))
    cut=np.zeros((len(q),2))
    for i in range(0,len(q),32):
        sl=slice(i,i+32)
        scores=q[sl]@bank.T
        split=np.partition(scores,-10,axis=1)[:,-10,None]
        more=scores>split+1e-9
        ties=np.abs(scores-split)<=1e-9
        left=(10-more.sum(1))/ties.sum(1)
        cut[sl]=np.column_stack((split[:,0],left))
        votes=more+left[:,None]*ties
        batch[sl]=votes.reshape(len(scores),256,384).sum(2)
    counts=np.stack([np.add.reduceat(np.roll(batch,-o,axis=1),np.r_[0,beam.ENDS[:-1]//384],axis=1)
                     for o in beam.OFFSETS])
    np.testing.assert_allclose(counts.sum(-1),10,rtol=0,atol=1e-10)
    assert np.all(counts.sum(1)>0)
    return cut,counts


def hits(ids,score,cut,offset):
    ideal=np.where(score>cut[:,:1]+1e-9,1.,
                   np.where(np.abs(score-cut[:,:1])<=1e-9,cut[:,1:],0.))
    overlap=np.minimum(beam_probe.membership(score),ideal)
    # Each row reports all mass, late mass by tree and mass at the paired old placements.
    late=group(offset,ids)
    old=group((offset+128)%256,ids)
    assert np.all(late[old>=3]==0)
    return np.column_stack([overlap.sum(1)]+[(overlap*(g==j)).sum(1)
                            for g in (late,old) for j in beam.LATE])


def ratio(numerator,denominator):
    a=numerator.reshape(48,16).sum(1)
    b=denominator.reshape(48,16).sum(1)
    ids=breadth_probe.draws()
    draws=a[ids].sum(1)/b[ids].sum(1)
    return dict(estimate=float(a.sum()/b.sum()),ci95=np.quantile(draws,[.025,.975]).tolist())


def compare(x,mass):
    held=x[:,:,1:7].sum(2)
    paired=x[ORDERS,:,7:].sum(2)
    available=mass[:,:,3:].sum(2)
    return dict(late=ratio(held.sum(0),available.sum(0)),old=ratio(paired.sum(0),available.sum(0)),
                difference=ratio((held-paired).sum(0),available.sum(0)),
                total=ratio(x[:,:,0].sum(0),mass.sum((0,2))))


def view(x,mass,logs):
    held=x[:,:,1:7]
    paired=x[ORDERS,:,7:]
    denom=mass[:,:,3:]
    assert (held<=denom+1e-8).all() and (paired<=denom+1e-8).all()
    result=dict(**compare(x,mass),recovered=held.sum(1).tolist(),older=paired.sum(1).tolist(),
                by_age=(held.sum((0,1))/denom.sum((0,1))).tolist(),
                old_age=(paired.sum((0,1))/denom.sum((0,1))).tolist(),
                rotation=(held.sum((1,2))/denom.sum((1,2))).tolist(),
                all_per_rotation=(x[:,:,0].mean(1)/10).tolist())
    if logs:
        alive=np.concatenate([a['counts'] for a in logs])>0
        last=alive[:,np.arange(6),beam.HEIGHTS[3:]-1]
        result.update(alive=alive.mean(0).tolist(),last=last.mean(0).tolist(),
                      changes=sum(int(a['changes'].sum()) for a in logs))
    return result


def decision(d):
    plain=d['Plain']
    check=d['First']
    point=(plain['late']['estimate']>=.05-1e-12 and plain['total']['estimate']>=-.01-1e-12
           and check['late']['estimate']>0)
    lower=(plain['late']['ci95'][0]>0 and check['late']['ci95'][0]>0 and
           plain['total']['ci95'][0]>=-.01-1e-12)
    return 'negative' if not point else 'success' if lower else 'inconclusive'
