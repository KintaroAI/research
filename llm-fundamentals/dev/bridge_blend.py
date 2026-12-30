"""F226. Mix two archived byte distributions at fixed request times."""
from pathlib import Path
import json
import math
import sys

import numpy as np

import audit225 as source
from audit216 import close, digest, load, win
from audit217 import interval

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00214-bridge-blend.json'
SHARES = dict(Base=0.,Mix01=.01,Mix10=.10,Mix50=.50,Last4=1.,Swap10=.10)
LN2 = math.log(2)


def mix(base,last,share,swap=False):
    """Natural log probabilities. A padded zero contributes exactly zero."""
    if not 0<=share<=1 or base.shape!=last.shape:
        raise ValueError('invalid mixture')
    other = last[:,::-1] if swap else last
    if share==0:
        return base.copy()
    if share==1:
        return other.copy()
    out = np.logaddexp(base+math.log1p(-share),other+math.log(share))
    return np.where((base==0)&(other==0),0.,out)


def hand():
    a,b = np.log([[.8,.5,.125,1.],[.2,.1,.625,1.]])
    return float(abs(mix(a,b,.1)-np.log([.74,.46,.175,1.])).max())


def read_letters(path,rows,arm,meta,endpoint):
    assert meta['sha']==digest(path)
    with np.load(path) as data:
        source.audit219.schedule(data['positions'],rows,arm)
        x = data['letters']
    assert x.shape==(len(rows),2,2,4) and np.isfinite(x).all() and x.max()<=0
    for r,row in zip(x,rows,strict=True):
        a,b = row['pair']
        assert len(a)==len(b) in (3,4) and not r[:,:,len(a):].any()
    np.testing.assert_array_equal(x.sum(-1)/LN2,endpoint)
    return x


def bind(previous,*inputs):
    source.main(previous,*inputs)
    spec = load(SPEC)
    assert spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    rows = load(inputs[-2]/'setup.json')['rows']
    prior = load(previous/'verified.json')
    payload,denominators = {},[]
    for seed in source.SEEDS:
        scores = prior['results'][seed]
        arrays = {}
        for arm in ('Base','Last4'):
            arrays[arm] = read_letters(previous/f'{seed}-{arm}.npz',rows,arm,
                                       prior['trials'][seed][arm],scores[arm]['scores'])
        a,b = arrays['Base'],arrays['Last4']
        np.testing.assert_array_equal(mix(a,b,0),a)
        np.testing.assert_array_equal(mix(a,b,1),b)
        np.testing.assert_array_equal(mix(a,b,1,True),b[:,[1,0]])
        denominators.extend(scores[tag]['far']['both'] for tag in ('Last4','Dense'))
        payload[seed] = (a,b,np.array(scores['Dense']['scores']))
    code = {name:digest(HERE/(name+'.py')) for name in
            ('bridge_blend','audit216','audit217','audit219','audit225')}
    gates = spec['input']+spec['control']+spec['measurement']
    values = [(0,4),(min(denominators),4),(0,4),(0,2),(hand(),4)]
    obs = [dict(group=g['group'],metric=g['metric'],value=v,count=n)
           for g,(v,n) in zip(gates,values,strict=True)]
    meta = dict(spec_sha256=digest(SPEC),code=code,archive=digest(previous/'verified.json'),
                observations=obs,numpy=np.__version__)
    return meta,payload


def stats(x):
    hits = ((x[:,0,0]>x[:,0,1])&(x[:,1,1]>x[:,1,0])).astype(int)
    correct = -(x[:,0,0]+x[:,1,1])/2
    other = -(x[:,0,1]+x[:,1,0])/2
    return hits,correct,other


def summarize(x,base,ix):
    def ci(d):
        return np.percentile(d[ix].mean(1),[2.5,97.5]).tolist()
    hit,c,f = stats(x)
    reference,bc,bf = stats(base)
    gain = hit-reference
    return dict(n=len(x),both=int(hit.sum()),correct_bits=float(c.mean()),other_bits=float(f.mean()),
                shared=int((hit&reference).sum()),won=int((gain==1).sum()),lost=int((gain==-1).sum()),
                gain=float(gain.mean()),ci=ci(gain),correct_delta=float((c-bc).mean()),
                correct_ci=ci(c-bc),other_delta=float((f-bf).mean()),other_ci=ci(f-bf))


def decide(results):
    starts = {}
    for s,record in results.items():
        medium = record['Mix10']['medium']['both']-record['Base']['medium']['both']
        far = record['Mix10']['far']
        keep = medium>=-5
        hot = 2*far['both']>=record['Last4']['far']['both']
        dense = 5*far['both']>=4*record['Dense']['far']['both']
        common = keep and far['ci'][0]>0 and far['correct_delta']<0
        starts[s] = dict(medium_change=medium,preserved=keep,half_last=hot,dense80=dense,
                         improved=far['ci'][0]>0,lower_cost=far['correct_delta']<0,
                         passed=common and hot,full=common and dense)
    def outcome(label):
        return 'success' if all(r[label] for r in starts.values()) else 'negative'
    return dict(starts=starts,decision=outcome('passed'),full=outcome('full'))


def evaluate(payload):
    ix = np.random.default_rng(226).integers(128,size=(5000,128))
    results = {}
    for s,(base,last,dense) in payload.items():
        scores = {arm:mix(base,last,share,arm=='Swap10').sum(-1)/LN2 for arm,share in SHARES.items()}
        scores['Dense'] = dense
        results[s] = {arm:{g:summarize(x[sl],scores['Base'][sl],ix)
                           for g,sl in source.SLICES.items()} for arm,x in scores.items()}
    return dict(shares=SHARES,results=results,summary=decide(results))


def verify(payload,saved):
    """Independent probability arithmetic and recount of every arm and decision."""
    draws = np.random.default_rng(226).integers(0,128,(5000,128))
    passed,full = [],[]
    for s,(base,last,dense) in payload.items():
        controls = dict(Dense=dense)
        for tag,pct in [('Base',0),('Mix01',1),('Mix10',10),('Mix50',50),('Last4',100),('Swap10',10)]:
            other = last[:,[1,0]] if tag=='Swap10' else last
            direct = np.log(((100-pct)*np.exp(base)+pct*np.exp(other))/100)
            mixed = mix(base,last,pct/100,tag=='Swap10')
            close(direct,mixed,1e-12)
            assert not mixed[(base==0)&(other==0)].any()
            # Preserve original FP64 ties at both archived endpoints.
            terms = base if pct==0 else last if pct==100 else direct
            controls[tag] = sum(terms[...,i] for i in range(4))/LN2
        for g,sl in source.SLICES.items():
            original = controls['Base'][sl]
            for tag,x in controls.items():
                current = x[sl]
                r = saved['results'][s][tag][g]
                assert r['both']==sum(map(win,current)) and r['n']==128
                pair = interval(current,original,draws)
                assert pair=={k:r[k] for k in pair}
                for label,i,j in [('correct',0,1),('other',1,0)]:
                    cost = np.array([-(v[0][i]+v[1][j])/2 for v in current])
                    cost0 = np.array([-(v[0][i]+v[1][j])/2 for v in original])
                    close(r[label+'_bits'],cost.mean())
                    close(r[label+'_delta'],cost.mean()-cost0.mean())
                    close(r[label+'_ci'],np.quantile((cost-cost0)[draws].mean(1),[.025,.975]))
        result = saved['results'][s]
        preserve = result['Base']['medium']['both']-result['Mix10']['medium']['both']<=5
        far = result['Mix10']['far']
        ready = preserve and far['ci'][0]>0 and far['correct_bits']<result['Base']['far']['correct_bits']
        passed.append(ready and far['both']>=result['Last4']['far']['both']/2)
        full.append(ready and far['both']>=4*result['Dense']['far']['both']/5)
        item = saved['summary']['starts'][s]
        assert item['passed']==passed[-1] and item['full']==full[-1]
    for k,tests in [('decision',passed),('full',full)]:
        assert saved['summary'][k]==('success' if all(tests) else 'negative')


def main(mode,out,*inputs):
    if not __debug__:
        raise RuntimeError('verification requires assertions')
    meta,payload = bind(*inputs)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    if mode=='preflight':
        result = meta
        print(meta['observations'])
    else:
        assert mode in ('run','verify') and meta==load(path)
        source.audit219.admitted(meta,load(SPEC))
        result = dict(setup=digest(path),**evaluate(payload))
        if mode=='verify':
            assert result==load(out/'scores.json')
            verify(payload,result)
        print(result['summary'])
        path = out/('verified.json' if mode=='verify' else 'scores.json')
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
