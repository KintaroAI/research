"""F566. Pair whole questions and both arrival cohorts under each cap."""
import numpy as np
from recsa_doublebank_stats import SCOPES,bounds,masks,MARKS
from recsa_sharedprice_stats import summary,outcome
from recsa_spread_search import RUN,BASE


def standard(effects,controls,extras=(True,True)):
    ok,clear = extras
    for k in controls:
        d = effects[k]
        ok &= d['covered'][0]>=120 and d['two'][0]>=60
        ok &= d['present'][0]>=.0015 and d['balanced'][0]>=.00075
        ok &= d['missing'][0]>=-.001 and d['harm']<=.02
        clear &= min(d[s][1] for s in ('covered','two','present','balanced'))>0
        clear &= d['missing'][1]>-.002
    return outcome(ok,clear)


def verdict(scores,work):
    terms = scores['pooled']['effects']
    costs = work['search']
    ratio = costs['Fair16']['reads']['total']/costs['Sample']['reads']['total']
    confident = terms['Shift']['balanced'][1]>0
    ok = ratio<=1.1 and terms['Shift']['balanced'][0]>0
    ok &= min(scores[k]['effects']['Sample']['balanced'][0] for k in ('earlier','later'))>0
    primary = standard(terms,('Mix','Sample'),(ok,confident))
    return dict(decision=primary,singles=standard(terms,('Even','RareKeys')),reads=ratio)


def assess(truth,prices,recent,selections,access,work):
    source = (truth[1]>=0).astype(int)
    ix = np.stack((source,1-source))
    rows,slices = {},{}
    for k in (*RUN,*BASE):
        idx,pair = selections[k]
        cover = masks(truth,idx,pair)
        change = (recent[None]-prices[k])[ix,np.arange(6144)]
        gain = change.mean(2)
        rows[k] = dict(**{field:h*1. for field,h in cover.items()},delta=change,present=gain[0],
                       missing=gain[1],balanced=gain.mean(0),harm=(gain[1]<0)*1.)
    ref = rows['Fair16']
    for scope,sl in SCOPES.items():
        table,contrasts = {},{}
        for k,row in rows.items():
            values = {field:int(row[field][sl].sum()) for field in MARKS}
            table[k] = dict(**summary(row['delta'][:,sl]),**values)
            if k=='Fair16':
                continue
            terms = {name:bounds(ref[name]-row[name],scope,name in MARKS)
                     for name in (*MARKS,'present','missing','balanced')}
            terms['harm'] = float((ref['harm'][sl]-row['harm'][sl]).mean())
            contrasts[k] = terms
        reached = {k:r[:,:,sl].sum((0,2)).astype(int).tolist() for k,r in access.items()}
        slices[scope] = dict(table=table,effects=contrasts,access=reached)
    return dict(**slices,**verdict(slices,work))
