"""F299. Positives from one stream. Downstream labels are evaluation only."""
from pathlib import Path

import numpy as np
import bridge_probe
import neighbor_probe as family

ARMS = ('Adjacent','Rotate','Protected')
SPEC = Path(__file__).resolve().parents[1]/'tasks/00287-subword-adjacent.json'


def draw(train):
    candidates = np.random.default_rng(2991).choice(len(train)-79,1280*256,replace=False)
    x = train[candidates[:,None]+np.arange(80)].reshape(1280,256,80)
    accepted = np.ones(len(x),bool)
    for part in (x[:,:,:64],x[:,:,64:]):
        keys = np.ascontiguousarray(part).view('V'+str(part.shape[2]*2)).squeeze(2)
        ordered = np.sort(keys,axis=1)
        accepted &= (ordered[:,1:]!=ordered[:,:-1]).all(1)
    idx = np.flatnonzero(accepted)[:1024]
    assert len(idx)==1024
    return candidates.reshape(1280,256)[idx],x[idx]


def order():
    return bridge_probe.schedule()-bridge_probe.RESERVED


def animals(wire,center,panel,text):
    assert wire.shape==(11*336,1024) and center.shape==(512,)
    x = wire.view('<f2').astype('f8')
    sim,scores = family.scores((x-center).reshape(-1,336,512))
    result,nearest = family.measure(sim,scores,panel,text)
    result['spread'] = family.spread(wire,x)
    return result,dict(wire=wire,center=center,nearest=nearest,sim=sim,**scores)


def decision(views,recall):
    readings = {k:v['full']['intact'] for k,v in views.items()}
    checks,paired,passed = {},{},{}
    for k in ('Adjacent','Protected'):
        rec = readings[k]
        full = views[k]['full']
        gap = paired[k] = {j:family.delta(rec,v) for j,v in readings.items() if j!=k}
        tests = checks[k] = dict(accuracy=rec['estimate']>=.4,lower=rec['ci95'][0]>.25,
                                 sides=min(rec['directions']+rec['orientations'])>.25,
                                 pool=full['pool']['p5']['estimate']>.25,
                                 neutral=full['over_neutral']['ci95'][0]>0,
                                 spread=not views[k]['spread']['collapsed'])
        tests.update({ref:gap[ref]['ci95'][0]>0 for ref in ('Rotate','Mean','Trigram')})
        passed[k] = all(tests.values())
    r = recall['Protected']
    combined = (passed['Protected'] and paired['Protected']['Adjacent']['ci95'][0]>-.05
                and all(r[tag]['token']>=max(.95,r['donor_'+tag]['token']+.30) for tag in ('on','nn')))
    return dict(passed=passed,paired=paired,checks=checks,combined=combined,
                decision='success' if passed['Adjacent'] else 'negative')
