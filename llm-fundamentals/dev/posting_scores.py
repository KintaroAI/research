"""F479. Pair source-present queries. Count actual work in both banks."""
import numpy as np


def summarize(results):
    rows, indicators = {}, {}
    for name, (top, work) in results.items():
        hits = work[:, 5].astype(bool)
        present = work[:, 6].astype(bool)
        ref = results['Full'][1][:, 5].astype(bool)
        assert not (hits & ~present).any() and (hits <= work[:, 4]).all()
        assert top.shape == (len(work), 8) and work.shape[1] == 8
        indicators[name] = hits[present]
        row = dict(top1=int(work[:, 7].sum()), top8=int(hits.sum()),
                   reached=int(work[:, 4].sum()), retained=int((ref & hits).sum()),
                   lost=int((ref & ~hits).sum()), added=int((hits & ~ref).sum()))
        for phase, select in [('present', present), ('absent', ~present)]:
            part = work[select, :4]
            row[phase] = dict(zip(('visits','unique','probes','ties'), part.mean(axis=0).tolist(), strict=True))
            row[phase]['max'] = part.max(axis=0).tolist()
            row[phase]['p95'] = np.percentile(part,95,axis=0).tolist()
        rows[name] = row
    return rows, indicators


def intervals(indicators):
    rng = np.random.default_rng(4791)
    hits = indicators['Rescore32'].astype('f8')
    full = indicators['Full'].astype('f8')
    assert len(full) == 1536
    vals = np.stack([hits, hits-.90*full])
    draws = []
    for _ in range(50):
        j = rng.integers(768,size=(100,2,768))+np.array([0,768])[None,:,None]
        draws.append(vals[:,j].mean(axis=(2,3)))
    ci = np.percentile(np.concatenate(draws,axis=1),[2.5,97.5],axis=1)
    return dict(zip(('coverage','net'), np.vstack([vals.mean(axis=1),ci]).T.tolist(), strict=True))


def decide(rows, ci):
    a, b = rows['Rescore32'], rows['Full']
    assert b['top8'] > 0
    enough = 10*a['top8'] >= 9*b['top8'] and 20*a['retained'] >= 17*b['top8']
    work = all(4*a[q]['visits'] <= b[q]['visits'] for q in ('present','absent'))
    def status(point, lower):
        return 'negative' if not point else 'success' if lower else 'inconclusive'
    return dict(budget=status(enough and work, ci['net'][1]>0),
                utility=status(ci['coverage'][0]>=.25, ci['coverage'][1]>.20),
                scale=status(enough, ci['net'][1]>0))


def verdict(report):
    return {key:report[str(n)]['guards'][key] for key,n in
            (('budget',65536),('utility',65536),('scale',524288))}
