"""F534. Resample target identities, keeping all occurrences together."""
import numpy as np
from recsa_wordsearch import METHODS


def changes(difference,total=False):
    x = np.asarray(difference,dtype=float)
    assert x.ndim==1 and len(x)%48==0
    matrix = x.reshape(3,16,-1)
    words = matrix.sum(2) if total else matrix.mean(2)
    draw = np.random.default_rng(5342).integers(16,size=(5000,3,16))
    rows = words[np.arange(3)[None,:,None],draw]
    if total:
        aggregate = rows.sum((1,2))
        groups = words.sum(1)
        first = int(x.sum())
    else:
        aggregate = rows.mean((1,2))
        groups = words.mean(1)
        first = float(x.mean())
    return dict(overall=[first,*np.percentile(aggregate,[2.5,97.5]).tolist()],classes=groups.tolist())


def decide(access,benefit,harms):
    controls = [access[k]['overall'] for k in ('Name','Lexical')]
    def tag(ok,clear):
        return 'negative' if not ok else 'success' if clear else 'inconclusive'
    d = benefit['overall']
    costs = [v['overall'] for v in harms.values()]
    return dict(access=tag(min(x[0] for x in controls)>=12,min(x[1] for x in controls)>0),
                utility=tag(d[0]>=.10 and min(benefit['classes'])>=0,d[1]>0),
                safety=tag(max(x[0] for x in costs)<=.05,max(x[2] for x in costs)<=.05))


def summarize(cost,hits,work):
    result = dict(comparisons=work)
    result['reader'] = {k:dict(bits=float(v['bits'].mean()),role=v['bits'].reshape(3,-1).mean(1).tolist(),
               first=int(v['first'].sum()),first_role=v['first'].reshape(3,-1).sum(1).tolist())
               for k,v in cost.items()}
    base,hard = cost['Age4'],cost['Hard']
    result['vsAge4'] = {k:changes(base['bits']-v['bits']) for k,v in cost.items() if k!='Age4'}
    result['harm'] = changes(hard['bits']-base['bits'])
    result['vsHard'] = {k:changes(v['bits']-hard['bits']) for k,v in cost.items() if k!='Hard'}
    if hits:
        result['hits'] = {k:{m:int(s.sum()) for m,s in scores.items()} for k,scores in hits.items()}
        for k in METHODS:
            chosen = hits[k]['hit']
            EQ = np.testing.assert_array_equal
            EQ(cost[k]['bits'][chosen],cost['TrueGroup']['bits'][chosen])
            result['hits'][k]['role'] = chosen.reshape(3,-1).sum(1).tolist()
            saving = base['bits']-cost[k]['bits']
            result['hits'][k]['from_correct'] = float(saving[chosen].sum()/len(saving))
            result['hits'][k]['from_other'] = float(saving[~chosen].sum()/len(saving))
        result['access'] = {k:changes(hits['Hard']['hit'].astype(int)-hits[k]['hit'],True)
                            for k in METHODS if k!='Hard'}
    return result


def fixtures():
    def row(a,b,c):
        return dict(overall=[a,b,c],classes=[a,a,a])
    access = dict(Name=row(12,1,24),Lexical=row(15,1,25))
    failures = dict(Absent=row(.02,0,.05),Singleton=row(0,-.01,.05))
    assert set(decide(access,row(.1,.01,.2),failures).values())=={'success'}
    failures['Absent'] = row(.03,0,.051)
    assert decide(access,row(0,.01,.2),failures)==dict(access='success',utility='negative',safety='inconclusive')
    failures['Absent'] = row(.051,0,.06)
    access['Name'] = row(12,0,24)
    assert decide(access,row(.1,0,.2),failures)==dict(access='inconclusive',utility='inconclusive',safety='negative')
    access['Lexical'] = row(11,2,19)
    assert decide(access,row(.1,0,.2),failures)['access']=='negative'
    assert changes(np.ones(384),True)['overall']==[384.,384.,384.]
    assert changes(np.repeat([1.,2.,3.],32))['overall']==[2.,2.,2.]
    return 6
