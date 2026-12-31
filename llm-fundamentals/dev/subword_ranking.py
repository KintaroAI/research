"""F496. Keep an offline rank test separate from absolute forecast quality."""
import numpy as np
from subword_policy import METHODS,ALL,FIELDS


def offline(metrics):
    out = {}
    for name,table in zip(ALL,metrics,strict=True):
        means = dict(zip(FIELDS,table.mean(axis=(0,1,2)).tolist(),strict=True))
        means['error'] = (means['error2']/means['norm2'])**.5
        out[name] = means
    return out


def rank(scores):
    return sorted(METHODS,key=lambda k:scores[k])


def order(test,values,sample):
    best = rank({name:values[name].mean() for name in test})
    reverse = []
    point = 0
    wins = np.zeros(len(sample),dtype=int)
    for i,a in enumerate(test):
        for b in test[i+1:]:
            margin = values[b]-values[a]
            if margin.mean()>0:
                point += 1
            else:
                reverse.append((a,b))
            wins += margin[sample].mean(1)>0
    lo,hi = np.quantile(wins,[.025,.975])
    decision = ('negative' if point<8 or test[0]!=best[0] else
                'success' if lo>5 else 'inconclusive')
    return dict(order=best,reversed=reverse,pairs=[point,float(lo),float(hi)],decision=decision)


def guard(bits,error):
    def passes(i):
        return bits[i]<.02 and error[i]<.005
    return 'negative' if not passes(0) else 'success' if passes(2) else 'inconclusive'


def compare(raw):
    replay = {case:offline(raw[case+'_stats']) for case in ['validation','report']}
    test = rank({k:v['error'] for k,v in replay['validation'].items()})
    sample = np.random.default_rng(4961).integers(16,size=(5000,16))
    def interval(d):
        return [float(d.mean()),*np.percentile(d[sample].mean(1),[2.5,97.5]).tolist()]
    table = {}
    for label,start in [('complete',0),('tail',3072)]:
        bits,err,rows = {},{},{}
        for method in ALL:
            choice = raw[method+'_choice'][:,start:]
            bits[method] = raw[method+'_bits'][:,start:].mean(1)
            err[method] = (choice!=raw['target'][:,start:]).mean(1)
            db = interval(bits[method]-bits['Full'])
            de = interval(err[method]-err['Full'])
            rows[method] = dict(bits=float(bits[method].mean()),error=float(err[method].mean()),
                    change=int((choice!=raw['Full_choice'][:,start:]).sum()),delta=db,rate=de,
                    quality=guard(db,de))
        table[label] = dict(rows=rows,**order(test,bits,sample))
    return dict(replay=replay,ranking=test,forecast=table,decision=table['complete']['decision'])
