"""F555. Whole-stream resampling and separate coverage and forecast requirements."""
import numpy as np

from recsa_sharedprice_stats import summary,outcome
from recsa_repeatread_stats import interval,draws
from recsa_blendlist_index import NEW,FIXED

SAMPLE = draws()
PLACEMENT = ('first','two','covered')
REFERENCES = (*FIXED,'Tree','Lex','Shift')
METHODS = (*FIXED,*NEW)


def criteria(table):
    result = {}
    for label,minimum in [('covered',60),('two',30)]:
        values = [table[k]['effects'][label] for k in FIXED]
        result[label] = outcome(all(v[0]>=minimum for v in values),min(v[1] for v in values)>0)
    points = clear = True
    for k in REFERENCES:
        terms = table[k]['effects']
        points &= terms['balanced'][0]>0
        clear &= terms['balanced'][1]>0
        if k in FIXED:
            points &= terms['present'][0]>=.0015 and terms['balanced'][0]>=.00075
            points &= terms['missing'][0]>=-.001 and table[k]['harm']<=.02
            clear &= terms['present'][1]>0 and terms['missing'][1]>-.002
    result['reader'] = outcome(points,clear)
    return dict(**result,decision=outcome('negative' not in result.values(),
                                          'inconclusive' not in result.values()))


def masks(view,ix):
    assert not view['covered'][ix[1]].any()
    h = view['hit'][ix[0]]
    return dict(first=h[:,0],two=h.any(1),covered=view['covered'][ix[0]])


def flow(a,b,delta):
    groups = dict(new=~b&a,lost=b&~a,both=b&a,neither=~a&~b)
    return {name:[int(mask.sum()),float((delta*mask).mean())] for name,mask in groups.items()}


def change(x,y,g,h):
    diff = g-h
    terms = dict(present=diff[0],missing=diff[1],balanced=diff.mean(0))
    effects = {k:interval(d,SAMPLE) for k,d in terms.items()}
    for k in PLACEMENT:
        v = x[k]*1.-y[k]
        conf = interval(v,SAMPLE)
        effects[k] = [int(v.sum()),3072*conf[1],3072*conf[2]]
    return dict(effects=effects,harm=float(((g[1]<0)*1.-(h[1]<0)).mean()),
                flow={k:flow(x[k],y[k],diff[0]) for k in PLACEMENT})


def overlap(views,flags,a,b,mix):
    x,y = flags[a]['covered'],flags[b]['covered']
    assert (flags[mix]['covered']<=(x|y)).all()
    n = (views[a]['ids'][:,:,None]==views[b]['ids'][:,None]).sum((1,2))
    return dict(union=int((x|y).sum()),both=int((x&y).sum()),onlyA=int((x&~y).sum()),
                onlyB=int((~x&y).sum()),omitted=int(((x|y)&~flags[mix]['covered']).sum()),
                duplicates=int(n.sum()),max_duplicates=int(n.max()))


def measure(panel,views,cost):
    ix = panel['pairs']
    rows,flags,gains = {},{},{}
    for name in METHODS:
        z = (panel['recent']-cost[name])[ix]
        gains[name] = z.mean(2)
        mask = flags[name] = masks(views[name],ix)
        rows[name] = dict(**summary(z),**{k:int(v.sum()) for k,v in mask.items()})
    effects = {k:change(flags['Mix'],flags[k],gains['Mix'],gains[k]) for k in METHODS if k!='Mix'}
    diagnostic = {k:change(flags['Wide'],flags[k],gains['Wide'],gains[k]) for k in FIXED}
    shared = dict(half=overlap(views,flags,'Tree','Lex','Mix'),
                  full=overlap(views,flags,'Even','RareKeys','Wide'))
    return dict(rows=rows,effects=effects,wide=diagnostic,shared=shared,**criteria(effects))
