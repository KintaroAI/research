"""F555. Check paired decisions and all gain partitions from selected records."""
import numpy as np

from audit524 import close
from audit549 import stream_intervals

interval = stream_intervals()
METHODS = ('Even','RareKeys','Tree','Lex','Mix','Wide','Shift','Exact')


def recompute(labels,price,recent,idx,row):
    present,missing = idx
    assert not labels['all'][missing].any()
    hit = labels['hit'][present]
    marks = dict(first=hit[:,0],two=hit.any(1),covered=labels['all'][present])
    assert (marks['two']<=marks['covered']).all()
    for k,f in marks.items():
        assert row[k]==int(f.sum())
    savings = recent-price
    close(row['balanced'],savings.mean())
    for k,ix in zip(('present','missing'),idx):
        series = savings[ix]
        loss = np.maximum(0,-series.sum(1))
        side = row[k]
        assert side['harmed']==int((loss>0).sum())
        close([side[v] for v in ('saved','first','lost','worst')],
              [series.mean(),series[:,0].mean(),loss.sum(),loss.max()])
    return dict(**marks,gain=np.stack([savings[g].sum(1)/32 for g in idx]))


def comparison(x,y,record):
    effects = record['effects']
    diff = x['gain']-y['gain']
    for name,row in zip(('present','missing','balanced'),[*diff,diff.mean(0)]):
        close(effects[name],interval(row))
    bad = ((x['gain'][1]<0).sum()-(y['gain'][1]<0).sum())/3072
    close(bad,record['harm'])
    for mode in ('first','two','covered'):
        contrast = x[mode].astype(int)-y[mode]
        close(effects[mode],np.asarray(interval(contrast))*3072)
        mask = x[mode]*2+y[mode]
        for code,name in enumerate(('neither','lost','new','both')):
            flag = mask==code
            close(record['flow'][mode][name],[int(flag.sum()),diff[0,flag].sum()/3072])
    return effects


def decisions(results):
    def stamp(ok,positive):
        return 'negative' if not ok else 'success' if positive else 'inconclusive'
    terms = results['effects']
    refs = [terms[k] for k in ('Even','RareKeys')]
    for key,minimum in dict(covered=60,two=30).items():
        point,low = np.min([d['effects'][key][:2] for d in refs],axis=0)
        assert results[key]==stamp(point>=minimum,low>0)
    valid = all(d['harm']<=.02 for d in refs)
    clear = True
    for e in (d['effects'] for d in refs):
        valid &= e['present'][0]>=.0015 and e['balanced'][0]>=.00075 and e['missing'][0]>=-.001
        clear &= min(e['present'][1],e['balanced'][1])>0 and e['missing'][1]>-.002
    good = [terms[k]['effects']['balanced'] for k in ('Tree','Lex','Shift')]
    valid &= all(v[0]>0 for v in good)
    clear &= all(v[1]>0 for v in good)
    assert results['reader']==stamp(valid,clear)
    components = [results[k] for k in ('covered','two','reader')]
    assert results['decision']==stamp('negative' not in components,'inconclusive' not in components)


def evaluate(data,prices,base,results):
    rows = np.arange(3072)
    idx = [rows+(base['present'][:3072]!=want)*3072 for want in (True,False)]
    stats = {k:recompute(data[k],prices[k],base['recent'],idx,results['rows'][k]) for k in METHODS}
    for mode,row in results['effects'].items():
        comparison(stats['Mix'],stats[mode],row)
    for mode,row in results['wide'].items():
        comparison(stats['Wide'],stats[mode],row)
    for pool,a,b,k in [('half','Tree','Lex','Mix'),('full','Even','RareKeys','Wide')]:
        duplicates = [len(set(x)&set(y)) for x,y in zip(data[a]['ids'],data[b]['ids'],strict=True)]
        left,right = (set(np.flatnonzero(stats[m]['covered'])) for m in (a,b))
        actual = set(np.flatnonzero(stats[k]['covered']))
        assert actual.issubset(left|right)
        assert results['shared'][pool]==dict(union=len(left|right),both=len(left&right),
            onlyA=len(left-right),onlyB=len(right-left),omitted=len((left|right)-actual),
            duplicates=sum(duplicates),max_duplicates=max(duplicates))
    decisions(results)
