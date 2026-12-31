"""F553. Reconstruct stream-level paired comparisons and costs."""
import numpy as np
from audit524 import close
from audit549 import stream_intervals

interval = stream_intervals()


def support(hits,covered,orig,r):
    record = r['address']
    for m,h in hits.items():
        assert h.shape==(3072,2)
        assert record['counts'][m]==dict(first=h[:,0].sum(),two=h.sum(),covered=covered.sum())
    assert record['counts']['Original']['two']==orig['hits']
    pairs = {m:h.any(1) for m,h in hits.items()}
    for i,f in enumerate(('first','two')):
        delta = hits['Found'][:,:i+1].sum(1)-hits['Exact'][:,:i+1].sum(1)
        close(record['gain'][f],np.asarray(interval(delta))*3072)
    point = all(d[0]>=30 for d in record['gain'].values())
    clear = all(d[1]>0 for d in record['gain'].values())
    expected = 'negative' if not point else 'success' if clear else 'inconclusive'
    assert record['decision']==expected
    return pairs


def scoring(label,row,prices,recent,hit,index):
    g = {}
    for mode,costs in prices.items():
        x = recent-costs
        t = row['rows'][mode]
        close(t['balanced'],x.mean())
        gains = []
        for name,ix in zip(('present','missing'),index):
            seq = x[ix]
            total = seq.sum(1)
            bad = total[total<0]
            pocket = t[name]
            assert pocket['harmed']==len(bad)
            close([pocket[k] for k in ('saved','first','lost','worst')],
                  [seq.mean(),seq[:,0].mean(),-bad.sum(),max(-bad,default=0)])
            gains.append(total/32)
        g[mode] = np.stack(gains)
    diff = g['Found']-g['Exact']
    baseline = g['Found']-g['Original']
    for k,z in dict(present=diff[0],missing=diff[1],balanced=diff.mean(0),
                    original=baseline.mean(0)).items():
        close(row['delta'][k],interval(z))
    harm = ((g['Found'][1]<0).sum()-(g['Exact'][1]<0).sum())/3072
    close(harm,row['extra_harm'])
    counter = 0
    for code,k in enumerate(('neither','gained','lost','retained')):
        ix = hit['Exact']*2+hit['Found']==code
        counter += ix.sum()
        p = row['partition'][k]
        assert p['n']==ix.sum()
        close(p['total'],diff[0,ix].sum()/3072)
        if ix.any():
            close(p['within'],diff[0,ix].mean())
        else:
            assert p['within'] is None
    assert counter==3072
    e = row['delta']
    scale = .5 if label=='RareKeys' else 1.
    point = (diff[0].mean()>=.003*scale and diff.mean()>=.0015*scale and baseline.mean()>0)
    point = point and harm<=.02 and diff[1].mean()>=-.001
    clear = e['missing'][1]>-.002 and all(e[k][1]>0 for k in ('present','balanced','original'))
    assert row['decision']==('negative' if not point else 'success' if clear else 'inconclusive')


def work(r):
    assert r['costs']==dict(candidates=16,raw_bytes=4096,extra_half_bytes=8192,
        folded_bytes=4096,learned_parameters=(20+1)*32+33,
        Shared=dict(hidden=127+2*255,projected=96+2*128),
        Pointer=dict(hidden=127,projected=32),trials=6144,
        computed_per_reader=24576,original_per_reader=12288)
