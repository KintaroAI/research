"""F561. Independent block draws, cohort alignment and retrieval criteria."""
import numpy as np
from audit524 import close

SCOPES = dict(earlier=(0,24),later=(24,48),pooled=(0,48))


def resample():
    rng = np.random.default_rng(5612)
    weights = np.zeros((5000,48))
    for s in range(4):
        batches = rng.integers(0,12,size=(5000,12))
        for k in range(12):
            weights[:,12*s+k] = (batches==k).sum(1)
    return weights


WEIGHTS = resample()


def ci(values,scope='pooled',rate=True):
    start,end = SCOPES[scope]
    window = slice(start,end)
    blocks = values.reshape(48,128).sum(1)[window]
    draw = WEIGHTS[:,window]@blocks
    factors = (end-start)*128 if rate else 1.
    return np.asarray([blocks.sum(),*np.quantile(draw,[.025,.975])])/factors


def decision(point,bounds):
    return 'negative' if not point else 'success' if bounds else 'inconclusive'


def score_scope(label,scope,marks,savings,access):
    a,b = SCOPES[label]
    ix = slice(a*128,b*128)
    for k,v in access.items():
        assert scope['access'][k]==int(v[ix].sum())
    valid = bound = True
    for k,x in savings.items():
        row = scope['table'][k]
        close(row['balanced'],x[:,ix].mean())
        for field,values in marks[k].items():
            assert row[field]==values[ix].sum()
        for flag,t in [('present',0),('missing',1)]:
            current = x[t,ix]
            bad = np.maximum(-current.sum(1),0)
            report = row[flag]
            close([report[k] for k in ('saved','first','worst','lost')],
                  [current.mean(),current[:,0].mean(),bad.max(),bad.sum()])
            assert report['harmed']==(bad>0).sum()
        if k=='Mix':
            continue
        dif = scope['mix'][k]
        gap = savings['Mix']-x
        for field,v in dict(present=gap[0],missing=gap[1],balanced=gap.mean(0)).items():
            close(ci(v.sum(1)/32,label),dif[field])
        for field,v in marks[k].items():
            close(ci(marks['Mix'][field].astype(int)-v,label,False),dif[field])
        mh = (savings['Mix'][1,ix].sum(1)<0).mean()-(x[1,ix].sum(1)<0).mean()
        close(mh,dif['harm'])
        if k in ('Even','RareKeys'):
            valid &= dif['covered'][0]>=120*(b-a)/48 and dif['two'][0]>=60*(b-a)/48
            valid &= dif['present'][0]>=.0015 and dif['balanced'][0]>=.00075
            valid &= dif['missing'][0]>=-.001 and dif['harm']<=.02
            bound &= min(dif[g][1] for g in ('balanced','present','two','covered'))>0
            bound &= dif['missing'][1]>-.002
        elif k in ('Tree','Lex','Shift'):
            valid &= dif['balanced'][0]>0
            bound &= dif['balanced'][1]>0
    assert scope['decision']==decision(valid,bound)


def history(arrival,marks,savings):
    for field in ('two','balanced'):
        def view(k):
            return marks[k]['two'].astype(float) if field=='two' else savings[k].mean((0,2))
        usual,rev,sample = map(view,('Mix','Reverse','Sample'))
        favor = np.r_[usual[:3072],rev[3072:]]
        later = np.r_[rev[:3072],usual[3072:]]
        close(ci(favor-later),arrival['effect'][field])
        close(ci(sample-later),arrival['rescue'][field])
    close(ci(sample-usual),arrival['cost'])
    a,r = arrival['effect'],arrival['rescue']
    level = decision(a['two'][0]>=.01 and a['balanced'][0]>=.0005,
                     min(a['two'][1],a['balanced'][1])>0)
    assert arrival['age']==level
    verdict = 'descriptive'
    if level=='success':
        point = all(3*r[k][0]>=a[k][0] for k in a) and arrival['cost'][0]>=-.001
        clear = arrival['cost'][1]>-.002 and min(v[1] for v in r.values())>0
        verdict = decision(point,clear)
    assert arrival['sample']==verdict


def evaluate(report,trial,prices,access,recent,old):
    result = report['metrics']
    marks = {k:{field:np.vstack([b[k][field] for b in trial]).any(0)
                for field in ('first','two','covered')} for k in trial[0]}
    gaps = {}
    cols = np.arange(6144)
    sides = np.flatnonzero(trial[0]['Mix']['present']==False)
    ix = np.zeros(6144,dtype=int)
    ix[sides] = 1
    for k,values in prices.items():
        diff = recent[None]-values
        gaps[k] = np.stack((diff[ix,cols],diff[1-ix,cols]))
    for label in SCOPES:
        score_scope(label,result[label],marks,gaps,access)
    history(result['arrival'],marks,gaps)
    for k,v in result['prior'].items():
        delta = old-prices[k][:,3072:]
        close(ci(np.r_[np.zeros(3072),delta.mean((0,2))],'later'),v)
    assert report['decision']==result['pooled']['decision']==result['decision']
