"""F365. Compare top-four coverage, arbitration and useful reads on the same questions."""
import numpy as np
import longrecall_probe as old
import storybank_probe as prior

METHODS = ('Mean+Rare','Rare','Mean','Sign','Sign+Rare')
CACHED = ('Grouped','Mixed')
SCANS = ('Mean','Sign','Grouped','Direct')
eq = np.testing.assert_array_equal


def archived_first(ids,records):
    """F361 stores four separately queried excerpts and ten ranks for each source."""
    assert ids.ndim==3 and ids.shape[1:]==(4,10) and len(ids)>=records
    return ids[:records,:,0].reshape(-1)


def decision(effects):
    return old.decision(dict(coverage=effects['coverage'],saved=effects['saved'],
                             over_grouped=effects['over_rare'],harm=effects['harm']))


def check():
    ok = {k:dict(estimate=.005,ci95=[.002,.008]) for k in ('coverage','saved','over_rare')}
    ok['harm'] = dict(estimate=0.,ci95=[-.001,.001])
    assert decision(ok)=='success'
    for k in ok:
        bad = dict(estimate=.005 if k=='harm' else 0.)
        assert decision({**ok,k:bad})=='negative'
        bad = dict(estimate=ok[k]['estimate'],ci95=[0,.005])
        assert decision({**ok,k:bad})=='inconclusive'
    return 8


def join(a,b,fused):
    assert np.logical_or(a,b)[fused].all()
    return dict(shared=int((a & b).sum()),union=int((a|b).sum()),
                both_retained=int((a & b & fused).sum()),
                learned_only=int((a & ~b).sum()),rare_only=int((b & ~a).sum()),
                added=int((fused & ~b).sum()),displaced=int((~fused & b).sum()))


def table(plan,choices,costs,refs,scans,used):
    labels,yes,no = old.visibility(plan)
    order = plan['query'].ravel()
    methods,top,kept,harm = {},{},{},{}
    for name in (*METHODS,*CACHED):
        record = choices[name]
        scores = prior.outcomes(labels,record['final'].reshape(-1,4),record,
                                costs[name]['first'],costs[name]['priced'],refs['suffix'][order])
        eq(scores['Guard'],costs[name]['guard'].mean(1))
        assert not scores['found'][no].any() and not scores['correct'][no].any()
        methods[name] = {kind:old.describe({k:v[ix] for k,v in scores.items()})
                         for kind,ix in [('present',yes),('absent',no)]}
        top[name] = scores['found'][yes]
        kept[name] = scores['Guard'][yes]
        harm[name] = scores['Guard'][no]
    exhaustive = {}
    for name in SCANS:
        match = scans[name].reshape(-1,4)[yes]==labels[yes,None]
        all_hits = match.any(1)
        top['all-'+name] = all_hits
        exhaustive[name] = dict(first=int(match[:,0].sum()),found=int(all_hits.sum()))
        if name in methods:
            exhaustive[name].update(retained=int((all_hits&top[name]).sum()),
                                    added=int((~all_hits&top[name]).sum()))
    cross = {k:join(top[k],top['Rare'],top['Mixed' if k=='Grouped' else k+'+Rare'])
             for k in ('Mean','Sign','Grouped')}
    x = 'Mean+Rare'
    delta = lambda a,b:top[a].astype('f8')-top[b]
    suffix = refs['suffix'].mean(1)
    vectors = dict(coverage=delta(x,'Rare'),saved=suffix-kept[x],over_rare=kept['Rare']-kept[x],
                   harm=harm[x]-suffix,vs_old=kept['Mixed']-kept[x],
                   mean_direct=delta('all-Mean','all-Direct'),mean_sign=delta('all-Mean','all-Sign'),
                   sign_old=delta('Sign','Grouped'),mean_rare=delta('Mean','Rare'),
                   mean_saved=suffix-kept['Mean'],sign_saved=suffix-kept['Sign'],
                   compressed_saved=suffix-kept['Sign+Rare'],compressed_vs_rare=kept['Rare']-kept['Sign+Rare'])
    effects = {k:old.interval(v) for k,v in vectors.items()}
    work = dict(internal=318,leaves=48,posting_max=int(used[:,:,2].max()),
                scored=float(used[:,:,3:].sum(-1).mean()))
    return dict(effects=effects,methods=methods,full=exhaustive,combined=cross,work=work,
                references={k:float(v.mean()) for k,v in refs.items()},decision=decision(effects))
