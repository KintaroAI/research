"""F528. Count retrieval and reader performance separately for matched pairs."""
import numpy as np
from recsa_openroute import METHODS


def strict(z):
    a,b,c,d = z.reshape(-1,4).T
    return (a>b)&(d>c)


def counts(w):
    return [int(w.sum()),int(w[::2].sum()),int(w[1::2].sum())]


def change(key,base):
    d = key.astype(int)-base.astype(int)
    early,late = d[::2],d[1::2]
    ix = np.random.default_rng(5282).integers(len(early),size=(5000,len(early)))
    def ci(z):
        return [int(z.sum()),*np.percentile(z[ix].sum(1),[2.5,97.5]).tolist()]
    return dict(total=ci(early+late),early=ci(early),later=ci(late),difference=ci(early-late))


def decision(delta):
    if delta['total'][0]<12 or delta['later'][0]<0:
        return 'negative'
    return 'success' if delta['total'][1]>0 else 'inconclusive'


def qualifies(good,bad):
    return good[0]>=18 and min(good[1:])>=8 and max(bad[1:])<=2


def fixtures():
    assert qualifies([18,8,10],[4,2,2])
    assert not qualifies([18,7,11],[0,0,0])
    assert not qualifies([19,9,10],[3,0,3])
    assert decision(dict(total=[12,.1],later=[0]))=='success'
    assert decision(dict(total=[12,0],later=[0]))=='inconclusive'
    assert decision(dict(total=[12,1],later=[-1]))=='negative'
    assert decision(dict(total=[11,1],later=[1]))=='negative'
    assert change(np.ones(384),np.zeros(384))['difference']==[0,0.,0.]
    return 8


def report(panel,views,ranks,common,forecasts):
    cue = panel['cue']
    search,seen,control,reading,answered = {},{},{},{},{}
    for arm in ('Hard','Base'):
        for style in ('Group','Full'):
            for strategy in ('Raw','Key','Displaced','Alone'):
                name = arm+style+strategy
                positions = views['positions'][ranks[name]]
                hits = positions//8==cue[:,None]//8
                seen[name] = hits[:,0]
                search[name] = dict(hits=counts(hits[:,0]),exact=counts(positions[:,0]==cue),
                                    eight=counts(hits.any(1)))
        for v in ('Raw','Key','Alone'):
            key = 'Common'+arm+v
            found = common[key]==np.arange(len(cue))[:,None]
            control[key] = dict(first=counts(found[:,0]),eight=counts(found.any(1)))
    for mode in ('Oracle','Age4',*METHODS):
        win = strict(forecasts[mode+'_scores'])
        answered[mode] = win
        best = forecasts[mode+'_first']==panel['tgt']
        row = dict(strict=counts(win),first=counts(best),both=counts(best.all(1)))
        if mode in METHODS:
            row.update(without_hit=counts(win&~seen[mode]),with_hit=counts(win&seen[mode]))
            # Showing the same group as the oracle must give the same output.
            for suffix in ('_scores','_first'):
                np.testing.assert_array_equal(forecasts[mode+suffix][seen[mode]],
                                              forecasts['Oracle'+suffix][seen[mode]])
        reading[mode] = row
    delta = {}
    for method in ('HardFull','HardGroup','BaseFull','BaseGroup'):
        delta[method] = change(seen[method+'Key'],seen[method+'Raw'])
    for method in ('HardFull','HardGroup'):
        delta[method+'Read'] = change(answered[method+'Key'],answered[method+'Raw'])
    outcomes = dict(retrieval=decision(delta['HardFull']),reader=decision(delta['HardFullRead']))
    return dict(decision=outcomes,search=search,common=control,reading=reading,change=delta,
                costs=dict(scan=len(views['positions']),unique_reads=int(forecasts['unique']),
                           HardGroup=int(ranks['Hard_work'].sum()),BaseGroup=int(ranks['Base_work'].sum())))
