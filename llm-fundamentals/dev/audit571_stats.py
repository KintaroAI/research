"""F571. Reconstruct paired estimates and independent work and decision checks."""
import numpy as np

from audit524 import close
from audit561_stats import ci,SCOPES,decision


def cost(w,charges,reads):
    assert w['tree']==[642,87] and w['reads']==2 and w['Shared']==[637,352]
    assert w['candidates']==16 and w['trials']==12288 and w['possible']==12288*2*5
    assert w['views']==sum(reads) and w['padded']==sum((n+31)//32*32 for n in reads)
    assert w['offline']==sum(q['offline'].sum() for q in charges)
    for k,entry in w['search'].items():
        v = np.vstack([s[k+'_work'] for s in charges])
        for label,values in zip('terms clues visits reached fallback events matched reads'.split(),
                                [*v.T,v[:,3]+v[:,4]],strict=True):
            assert entry[label]==dict(total=values.sum(),maximum=values.max())
    fields = 'tags requests matches row_reads col_reads offset_reads paired singleton sample sample_lists'.split()
    assert set(w['probes'])==set('Half Fill Pair Tags Shift'.split())
    for k,entry in w['probes'].items():
        data = np.vstack([s[k+'_probes'] for s in charges])
        for field,values in zip(fields,data.T,strict=True):
            assert entry[field]==dict(total=values.sum(),maximum=values.max())
        visits = np.vstack([s[k+'_work'] for s in charges])[:,2]
        assert (visits==data[:,6:9].sum(1)).all()
        limit = np.vstack([s['Mix_work'] for s in charges])[:,2]
        if k=='Pair':
            assert (visits<=limit).all()
        else:
            assert (visits==limit).all()


def verdict(result,work):
    pooled = result['pooled']['effects']
    ratio = work['search']['Half']['reads']['total']/work['search']['Sample']['reads']['total']
    close(result['reads'],ratio)
    for label,refs in [('decision',['Mix','Sample']),('singles',['Even','RareKeys'])]:
        points = lower = True
        if label=='decision':
            points &= ratio<=1.1 and pooled['Shift']['balanced'][0]>0
            lower &= pooled['Shift']['balanced'][1]>0
            for cohort in ('earlier','later'):
                points &= result[cohort]['effects']['Sample']['balanced'][0]>0
        for k in refs:
            vals = pooled[k]
            for field,min_gain in dict(covered=120,two=60,present=.0015,balanced=.00075).items():
                points &= vals[field][0]>=min_gain
                lower &= vals[field][1]>0
            points &= vals['harm']<=.02 and vals['missing'][0]>=-.001
            lower &= vals['missing'][1]>-.002
        assert result[label]==decision(points,lower)


def evaluate(result,work,availability,prices,access,recent):
    marks = {k:{field:np.stack([b[k][field] for b in availability]).any(0)
             for field in ('first','two','covered')} for k in prices}
    ids = np.arange(6144)
    ix = (~availability[0]['Mix']['present']).astype(int)
    gaps = {k:np.stack([recent-v[s,ids] for s in (ix,1-ix)]) for k,v in prices.items()}
    for cohort,(a,b) in SCOPES.items():
        summary = result[cohort]
        take = slice(a*128,b*128)
        for k,v in access.items():
            assert summary['access'][k]==v[:,:,take].sum((0,2)).tolist()
        for k,series in gaps.items():
            row = summary['table'][k]
            close(row['balanced'],series[:,take].mean())
            for name,mask in marks[k].items():
                assert row[name]==mask[take].sum()
            for t,key in enumerate(('present','missing')):
                d = series[t,take]
                loss = np.maximum(-d.sum(1),0)
                assert row[key]['harmed']==(loss>0).sum()
                close([row[key][n] for n in ('saved','first','lost','worst')],
                      [d.mean(),d[:,0].mean(),loss.sum(),loss.max()])
            if k=='Half':
                continue
            observed = summary['effects'][k]
            delta = gaps['Half']-series
            for field,values in dict(present=delta[0],missing=delta[1],balanced=delta.mean(0)).items():
                close(observed[field],ci(values.sum(1)/32,cohort))
            for field,values in marks[k].items():
                close(observed[field],ci(marks['Half'][field].astype(int)-values,cohort,False))
            harm = (gaps['Half'][1,take].sum(1)<0).mean()-(series[1,take].sum(1)<0).mean()
            close(harm,observed['harm'])
    verdict(result,work)
