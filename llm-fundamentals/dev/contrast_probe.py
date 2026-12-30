"""F277. Score successor search in the shared view and compare the fixed transfer panels."""
import numpy as np

import future_probe as probe
import subword_events as events
import subword_gallery as gallery
import subword_prior as prior
import subword_return as world
from subword_return import sha, values

FITS = ('Contrast','Shift')
REFERENCES = ('Raw','MSE')
SPEC = probe.HERE.parent/'tasks/00265-subword-contrast.json'
PRIOR = '0108cfbee87706771b615e7c8c8a2a4241f371433b95dd14fd2d48a38c0f76ce'


def fourway(left,right):
    """Compare each projected query to four independently projected successors."""
    assert left.shape==right.shape and len(left)%4==0
    def grouped(z):
        x = z.astype('f8').reshape(-1,4,512)
        norm = np.linalg.norm(x,axis=2,keepdims=True)
        assert np.isfinite(norm).all() and (norm>0).all()
        return x/norm
    x,y = grouped(left),grouped(right)
    sim = x@y.transpose(0,2,1)
    weights = gallery.vote(sim.reshape(-1,4)).reshape(sim.shape)
    return weights.diagonal(axis1=1,axis2=2).ravel(),(weights.max(2)<1).ravel()


def controls():
    x = np.tile(np.eye(512)[:4],(2,1)).reshape(-1,2,256)
    wrong = np.roll(x,1,axis=0)
    out = {}
    for k,y,goal in [('oracle',x,1.),('constant',x[[0]*8],.25),('wrong',wrong,0.)]:
        hits,ties = fourway(x,y)
        assert np.all(hits==goal) and np.all(ties==(k=='constant'))
        out[k] = float(hits.mean())
    return out


def history(x,y):
    h,ties = fourway(values(x),values(y))
    return dict(accuracy=float(h.mean()),ties=int(ties.sum()),source=sha(x),target=sha(y))


def time_score(name,x,y,ids):
    a,b = values(x),values(y)
    item = {}
    if name in REFERENCES:
        # Preserve the F273 native comparison to an untransformed future.
        hit,error,ties = probe.fourway(a,b)
        item['mse'] = float(error.mean())
    else:
        hit,ties = fourway(a,b)
    disjoint = ~(ids[:,:8,None]==ids[:,None,8:]).any((1,2))
    assert disjoint.any()
    item.update(accuracy=float(hit.mean()),strict=int((hit==1).sum()),
                ties=int(ties.sum()),disjoint=float(hit[disjoint].mean()))
    return item,hit


def temporal(pairs,ids):
    arms,votes = {},{}
    for name,(x,y) in pairs.items():
        arms[name],votes[name] = time_score(name,x,y,ids)
    columns = dict(accuracy=votes['Contrast'])
    for k in ('Shift',*REFERENCES):
        columns['vs_'+k.lower()] = votes['Contrast']-votes[k]
    return dict(arms=arms,n=len(ids),disjoint=int((~(ids[:,:8,None]==ids[:,None,8:]).any((1,2))).sum()),
                intervals=probe.intervals(columns))


def paired(arms,keys,panels,controls,lexical):
    """Preserve F273's episode, actor and pair resampling units for each diagnostic."""
    main = arms['Contrast']
    def balance(name):
        p = keys[name]
        return prior.balance(world.raw_fields(p['roles'],p['text']))
    first = balance('Contrast')
    out = {}
    for name in ('Shift',*REFERENCES):
        ref = arms[name]
        changes = events._confidence(panels['roles'],first-balance(name),5000,260)
        out[name] = dict(natural=probe.natural.paired(main['natural'],ref['natural']),
                         synthetic=gallery.paired(main['synthetic'],ref['synthetic']),
                         roles=dict(zip(events.STRATA,changes,strict=True)))
    for group,items in [('controls',controls),('lexical',lexical)]:
        out[group] = {k:probe.natural.paired(main['natural'],v) for k,v in items.items()}
    return out


def decision(temporal,contrast,paired):
    a = temporal['intervals']
    spread = contrast['spread']['report']
    item = contrast['natural']['full']['intact']
    time = dict(above_chance=a['accuracy']['ci95'][0]>.25,above_shift=a['vs_shift']['ci95'][0]>0)
    intact = dict(variance=spread['variance']>=.001,top=spread['top']<=.05)
    natural = dict(geometry=item['estimate']>=.4 and item['ci95'][0]>.25
                   and min(item['forward'],item['backward'])>.25,
                   joint=item['joint']['gain']['ci95'][0]>0)
    for name in ('Raw','Shift','MSE'):
        natural[name.lower()] = paired[name]['natural']['full']['ci95'][0]>0
    checks = dict(temporal=time,spread=intact,natural=natural)
    return checks,('success' if all(all(c.values()) for c in checks.values()) else 'negative')
