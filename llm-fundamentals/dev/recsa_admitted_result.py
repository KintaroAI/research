"""F548. Was an artificial inverse preference removed? Is there a useful gain?"""
import numpy as np
from recsa_interaction_model import verdict

OLD = ('Reference','Cosine','Overlap','Combine','Signal','Words','Exchange')
NEW = ('Exact',*(r+k for r in ('Found','Forced') for k in
                 ('Combine','Signal','Words','Exchange','LastCombine','LastSignal')))
N = 3072


def replay(old,raw,tag):
    views = {}
    for mode in ('Fold','Rare'):
        for b in (0,1):
            p = f'{mode}_{b}_'
            for k in ('truth','ask','Reference','Cosine','Overlap'):
                views[p+k] = old[p+k]
            for k in ('Combine','Signal','Words','Exchange'):
                views[p+k] = raw[p+tag+k]
    from recsa_interaction_model import measures
    return measures(views)


def verdicts(gains,totals,bottom):
    rare = totals['Rare']
    forced = gains['Rare']['ForcedCombine']
    # Exact cosine and lower-quartile requirements concern aggregate levels.
    stable = all(10*rare['FoundCombine'][j]>=9*rare['Exact'][j] for j in (0,1))
    flipped = bottom['Rare']['ForcedCombine']-bottom['Rare']['FoundCombine']>=N
    fold = gains['Fold']['ForcedCombine'][0][0]>=-30
    recovery = verdict(forced,[700,800]) if stable and flipped and fold else 'negative'
    useful = {m:verdict(gains[m]['Exact'],[30,30]) for m in ('Fold','Rare')}
    return dict(recovery=recovery,useful=useful)


def summary(old,raw):
    draws = np.random.default_rng(5454).integers(1536,size=(5000,3072),dtype='i4')
    draws[:,1536:] += 1536
    totals,bottom,changes = {},{},{}
    for label in ('Fold','Rare'):
        available = {name:np.zeros((N,16),bool) for name in (*OLD,*NEW)}
        lows = {k:0 for k in available}
        support = np.zeros(N,int)
        for b in (0,1):
            p = f'{label}_{b}_'
            truth = old[p+'truth']
            keep = truth>=0
            query = old[p+'ask'][keep]
            support[query] += 1
            for name,ok in available.items():
                picks = old[p+name] if name in OLD else raw[p+name]
                ok[query] = picks[keep]==truth[keep,None]
                lows[name] += int((raw[p+'Exact'][:,12:]==picks[:,:1]).any(1).sum())
        assert (support==1).all()
        hits = {k:np.maximum.accumulate(ok,axis=1)[:,[0,1,7,15]] for k,ok in available.items()}
        totals[label] = {k:v.sum(0).tolist() for k,v in hits.items()}
        assert len({c[-1] for c in totals[label].values()})==1
        bottom[label] = lows
        def paired(k,j):
            a,b = hits['FoundCombine'][:,j],hits[k][:,j]
            d = a.astype('i2')-b.astype('i2')
            bounds = np.percentile(d[draws].sum(1),[2.5,97.5])
            return [int(d.sum()),*bounds.tolist(),int((a&~b).sum()),int((b&~a).sum())]
        changes[label] = {k:[paired(k,j) for j in (0,1)]
                          for k in ('ForcedCombine','Exact','Combine','FoundWords','FoundSignal','FoundExchange')}
    return dict(totals=totals,bottom=bottom,gains=changes,decision=verdicts(changes,totals,bottom),
                original={k:replay(old,raw,k) for k in ('Found','Forced')},
                costs=dict(mined=49152**2+6144**2,fit_rows=3072*256,queries_per_family=2*3072,
                           finalists=16,records=2*3072*16,record_bytes=128*2,fold_scores=1342))
