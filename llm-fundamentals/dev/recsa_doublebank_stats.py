"""F561. Keep both retrieval orders and arrival epochs together on resampling."""
import numpy as np

from recsa_blendlist_index import charges
from recsa_sharedprice_stats import summary,outcome
from recsa_doublebank_search import NAMES,POLICIES

FULL = ('Even','RareKeys')
SCOPES = dict(pooled=slice(0,6144),earlier=slice(0,3072),later=slice(3072,6144))
MARKS = ('covered','first','two')


def bootstrap():
    rng = np.random.default_rng(5612)
    return np.hstack([rng.integers(12,size=(5000,12))+12*s for s in range(4)])


DRAWS = bootstrap()


def bounds(x,scope='pooled',count=False):
    s = SCOPES[scope]
    idx = DRAWS[:,s.start//128:s.stop//128]
    values = x.reshape(48,128).sum(1)[idx].sum(1)
    point = x[s].sum()
    if not count:
        values /= len(x[s])
        point /= len(x[s])
    return [float(point),*np.percentile(values,[2.5,97.5]).tolist()]


def decision(d,n):
    point = clear = True
    for k in FULL:
        x = d[k]
        point &= (x['covered'][0]>=120*n and x['two'][0]>=60*n and x['present'][0]>=.0015
                  and x['balanced'][0]>=.00075 and x['missing'][0]>=-.001 and x['harm']<=.02)
        clear &= (min(x[g][1] for g in ('covered','two','present','balanced'))>0
                  and x['missing'][1]>-.002)
    for k in ('Tree','Lex','Shift'):
        point &= d[k]['balanced'][0]>0
        clear &= d[k]['balanced'][1]>0
    return outcome(point,clear)


def tests(d):
    x,y,s = d['effect'],d['rescue'],d['cost']
    age = outcome(x['two'][0]>=.01 and x['balanced'][0]>=.0005,
                  min(v[1] for v in x.values())>0)
    if age!='success':
        return age,'descriptive'
    point = all(y[k][0]>=v[0]/3 for k,v in x.items()) and s[0]>=-.001
    clear = all(v[1]>0 for v in y.values()) and s[1]>-.002
    return age,outcome(point,clear)


def masks(truth,ids,pair):
    covered = (truth[:,:,None]==ids).any(2)
    seen = truth[:,:,None]==pair
    assert (seen.any(2)<=covered).all() and not covered[truth<0].any()
    return dict(first=seen[:,:,0].any(0),two=seen.any((0,2)),covered=covered.any(0))


def compare(rows,scope):
    ref = rows['Mix']
    ix = SCOPES[scope]
    contrasts,table = {},{}
    for k,r in rows.items():
        marks = {label:int(r[label][ix].sum()) for label in MARKS}
        table[k] = dict(**marks,**summary(r['delta'][:,ix]))
        if k=='Mix':
            continue
        changes = {key:bounds(ref[key]-r[key],scope,key in MARKS)
                   for key in (*MARKS,'present','missing','balanced')}
        changes['harm'] = float(np.mean(ref['harm'][ix]-r['harm'][ix]))
        contrasts[k] = changes
    return dict(table=table,mix=contrasts,decision=decision(contrasts,len(ref['two'][ix])/6144))


def arrival(rows):
    older = np.arange(6144)<3072
    a,b,r = rows['Mix'],rows['Reverse'],rows['Sample']
    effects,recovered = {},{}
    for key in ('two','balanced'):
        favored = np.where(older,a[key],b[key])
        disfavored = np.where(older,b[key],a[key])
        effects[key] = bounds(favored-disfavored)
        recovered[key] = bounds(r[key]-disfavored)
    info = dict(effect=effects,rescue=recovered,cost=bounds(r['balanced']-a['balanced']))
    age,sample = tests(info)
    return dict(**info,age=age,sample=sample)


def assess(truth,choices,prices,baseline,access):
    order = np.arange(6144)
    source = (truth[1]>=0).astype(int)
    recent = baseline['recent']
    rows = {}
    for k in NAMES:
        idx,pair = choices[k]
        flags = masks(truth,idx,pair)
        gains = (recent[None]-prices[k])[np.stack((source,1-source)),order]
        means = gains.mean(2)
        rows[k] = dict(**{key:x*1. for key,x in flags.items()},delta=gains,present=means[0],
                       missing=means[1],balanced=means.mean(0),harm=(means[1]<0)*1.)
    reports = {}
    for label,s in SCOPES.items():
        result = compare(rows,label)
        result['access'] = {k:int(z[:,s].sum()) for k,z in access.items()}
        reports[label] = result
    history = {k:bounds(np.r_[np.zeros(3072),
                        (baseline['held']-prices[k][:,3072:]).mean((0,2))],'later')
               for k in ('Mix','Sample','Wide')}
    return dict(**reports,prior=history,arrival=arrival(rows),decision=reports['pooled']['decision'])


def accounting(bank,raw,distinct,pad):
    stats = {k:charges(np.vstack([raw[f'{b}_{k}_work'] for b in range(2)])) for k in ('RareKeys',*POLICIES)}
    return dict(index=bank,lex=stats,half=[642,87],full=[1278,192],records=98304,
                tree_nodes=65535*256,tree_order=4*98304,stored_text=256*98304,
                folded=256*98304,halves=512*98304,comparison_records=16,selected=2,
                offline_record_scans=int(sum(raw[f'{b}_offline'].sum() for b in range(2))),
                trials=2*6144,views=distinct,padded=pad,possible=2*6144*len(NAMES)*2,
                Shared=[637,352])
