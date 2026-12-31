"""F551. Attribute changes to added, lost, retained and unavailable evidence."""
import numpy as np
from recsa_finalists_data import RANKERS,READERS


def judge(ci,family):
    factor=1 if family=='Fold' else .5
    if (ci['present'][0]<.003*factor or ci['balanced'][0]<.0015*factor or
            ci['missing'][0]<-.001 or ci['harm'][0]>.02 or
            min(ci[k][0] for k in ('original','forced'))<=0):
        return 'negative'
    if min(ci[k][1] for k in ('present','balanced','original','forced'))<=0 or ci['missing'][1]<=-.002:
        return 'inconclusive'
    return 'success'


def effect(values,indices):
    return {k:[float(x.mean()),*np.quantile(x[indices].mean(1),[.025,.975]).tolist()]
            for k,x in values.items()}


def assess(results):
    rows=results['pairs']
    rng=np.random.default_rng(5511)
    draws=rng.integers(1536,size=(5000,3072),dtype=np.int32)
    draws[:,1536:]+=1536
    report={}
    for family in ('Fold','Rare'):
        for reader in READERS:
            scores={}
            hits={}
            rank={}
            for m in RANKERS:
                p=family+'_'+m+'_'
                success=results[p+'match'][rows[0]]
                first=success[:,0]
                hits[m]=success.any(1)
                x=scores[m]=(results['recent']-results[p+reader])[rows].mean(2)
                rank[m]=dict(savings=x.mean(1).tolist(),harm=(x<0).sum(1).tolist(),
                             addresses=[int(first.sum()),int(hits[m].sum())])
            f=scores['Found']
            diff=f-scores['Exact']
            values=dict(present=diff[0],missing=diff[1],balanced=diff.mean(0),
                        harm=(f[1]<0).astype(float)-(scores['Exact'][1]<0),
                        original=(f-scores['Original']).mean(0),forced=(f-scores['Forced']).mean(0))
            ci=effect(values,draws)
            split=2*hits['Found'].astype(int)+hits['Exact'].astype(int)
            attrib={}
            for j,label in enumerate(('neither','lost','added','both')):
                take=split==j
                value=diff[0,take].sum()
                attrib[label]=dict(n=int(take.sum()),paid=float(value/len(take)),
                                   mean=float(value/take.sum()) if take.any() else None)
            assert abs(sum(g['paid'] for g in attrib.values())-ci['present'][0])<1e-12
            report[family+'_'+reader]=dict(metrics=rank,decision=judge(ci,family),ci=ci,by_match=attrib)
    return report
