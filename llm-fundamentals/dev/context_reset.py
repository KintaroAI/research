"""F00088. Separate a loss of recent context from a change of predictor."""
import argparse
import json
from pathlib import Path

import numpy as np

import within_text as f83

f77 = f83.f77
mt = f83.mt
ORIGINAL = '7762527525bfa6cb32f806c97d3210509c4cf827a59bb6c1aa3770c3f08a1ecf'
H = 1/256
REFS = ('Carry','Age','Equal')


def prior(saved):
    """Decode the advanced history masses. Independently switch and reset."""
    if saved is None:
        return f77.FIRST
    q = f77.STATE.unpack(saved)
    a,b = q[:8],q[8:]
    x,y = sum(a),sum(b)
    inv = 1./(x+y)
    keep = (1.-H)**2*inv
    one = H*(1.-H)*inv
    both = H**2*inv
    return (one*x+both*y,*(keep*u+one*v for u,v in zip(a,b)),
            one*y+both*x,*(keep*v+one*u for u,v in zip(a,b)))


def separate(emissions):
    """Forecast first. The next step reads only the packed 64-byte state."""
    assert emissions.ndim==3 and emissions.shape[1:]==(2,9)
    assert np.all((emissions>0.)&(emissions<=1.))
    n = len(emissions)
    observed = np.empty(n)
    states = np.empty((n,18))
    saved = None
    for start in range(0,n,1024):
        block = emissions[start:start+1024].reshape(-1,18).tolist()
        for i,likelihood in enumerate(block,start):
            before = prior(saved)
            states[i] = before
            # Store the two posterior vectors advanced one position, capped at 8.
            observed[i],saved,_ = f77.observe(before,likelihood)
    assert len(saved)==64==f77.STATE.size
    assert np.all((observed>0.)&(observed<=1.+1e-14)) and np.all(states>=0.)
    np.testing.assert_allclose(states.sum(1),1.,atol=1e-14,rtol=0)
    np.testing.assert_allclose(states[1:,0]+states[1:,9],H,atol=1e-14,rtol=0)
    return -np.log2(observed),states.reshape(n,2,9)


def base_case(raw,positions,cuts,mid,costs,pref,states,post,short):
    if positions is None:
        n = len(raw)-8
        case = dict(raw=mt.digest(raw),rows=n,groups=dict(all=f83.scores(costs,short,np.arange(n))))
        ids = {}
    else:
        case,ids = f83.measure(raw,positions,cuts,mid,costs,short)
    case['hashes'] = {k:mt.digest(z.tobytes()) for k,z in
                      dict(costs,states=states,pref=pref,posterior=post).items()}
    return case,ids


def flips(prob):
    """Changes in the larger prior mass. A tie favors the first tree."""
    return int(np.count_nonzero(np.diff(prob>.5)))


def group(n,scores,age_short,short):
    return dict(n=n,scores=scores,saved={k:scores[k]-scores['Separate'] for k in REFS},
                age_short=age_short,short=short)


def measure(costs,trace):
    n = len(trace['Separate'])
    cuts = trace['cuts']
    masks = f83.groups(n,cuts) if len(cuts) else dict(all=np.arange(n))
    groups = {}
    for k,idx in masks.items():
        values = {label:float(z[idx].mean()) for label,z in costs.items()}
        groups[k] = group(len(idx),values,float(trace['age_short'][idx].mean()),
                          float(trace['short'][idx].mean()))
    switches = {k:flips(trace[k.lower()+'_tree']) for k in ('Carry','Age','Separate')}
    return dict(rows=n,joins=len(cuts),groups=groups,flips=switches)


def combine(a,b):
    groups = {}
    for k,x in a['groups'].items():
        y = b['groups'][k]
        n = x['n']+y['n']
        def mean(v,w):
            return (v*x['n']+w*y['n'])/n
        scores = {label:mean(z,y['scores'][label]) for label,z in x['scores'].items()}
        groups[k] = group(n,scores,mean(x['age_short'],y['age_short']),mean(x['short'],y['short']))
    return dict(rows=a['rows']+b['rows'],joins=a['joins']+b['joins'],groups=groups,
                flips={k:u+b['flips'][k] for k,u in a['flips'].items()})


def decision(pair,cases,pools):
    checks = dict(benefit=[],protection=[],mechanism=[])
    def add(part,label,entry,where,reference,minimum):
        actual = entry['groups'][where]['saved'][reference]
        checks[part].append(dict(key=label,group=where,reference=reference,
                                required=minimum,actual=actual,passed=actual>=minimum))
    def protect(label,entry,tolerance):
        for ref in ('Carry','Age'):
            add('protection',label,entry,'all',ref,-tolerance)
    for first in (0,1):
        name = f'{pair}-32-{first}-Words'
        for ref,minimum in [('Age',.02),('Carry',.005)]:
            add('benefit',name+'-Across',pools[name]['Across'],'all',ref,minimum)
        name = f'{pair}-32-{first}-Fixed'
        for where,ref,minimum in [('all','Age',.02),('later','Age',.02),('first8','Carry',.05)]:
            add('mechanism',name+'-Within',pools[name]['Within'],where,ref,minimum)
        for width in (32,256):
            stem = f'-{width}-{first}-Words'
            for arm in ('Within','Across'):
                protect(pair+stem+'-'+arm,pools[pair+stem][arm],.005)
            for src in ('SS',pair[1]*2,pair,pair[::-1]):
                protect(src+stem,cases[src+stem],.01)
    for src in pair:
        protect('Solo-'+src,cases['Solo-'+src],.005)
    result = {k:all(t['passed'] for t in v) for k,v in checks.items()}
    return dict(**result,passed=result['benefit'] and result['protection'],checks=checks)


def inputs(args):
    payload = (args.original/'summary.json').read_bytes()
    assert mt.digest(payload)==ORIGINAL
    previous = json.loads(payload)
    assert previous['code']==mt.digest(Path(f83.__file__).read_bytes())
    _,probes,trees,memory = f77.inputs(args.base)
    assert previous['rate']==256 and previous['base']==f77.BASE
    assert previous['memory']==memory and memory['age']==memory['images']+64==3_883_640
    return previous,probes,trees,memory


def run(args):
    verify = args.action=='verify'
    if not verify:
        args.out.mkdir(parents=True,exist_ok=True)
        if any(args.out.iterdir()):
            raise FileExistsError('Choose an empty directory')
    previous,probes,trees,memory = inputs(args)
    texts = f83.wb.slices(probes)
    prior_cases,prior_pools,cases,pools = {},{},{},{}
    if verify:
        from check_context_reset import Reader
        reader = Reader(probes,trees)

    def evaluate(name,raw,positions,cuts,mid):
        emissions,costs,pref,states,post,age_short = f83.predict(raw,trees)
        old,ids = base_case(raw,positions,cuts,mid,costs,pref,states,post,age_short)
        assert old==previous['cases'][name]
        prior_cases[name] = old
        with np.load(args.original/(name+'.npz'),allow_pickle=False) as z:
            compare = dict(costs,cuts=cuts,short=age_short,split=mid)
            assert set(z.files)==set(compare)
            for k,v in compare.items():
                np.testing.assert_array_equal(z[k],v)
        costs['Separate'],new = separate(emissions)
        trace = dict(Separate=costs['Separate'],cuts=cuts,age_short=age_short,
                     short=new[:,:,:8].sum((1,2)),age_tree=states[:,1].sum(1),
                     carry_tree=pref,separate_tree=new[:,1].sum(1))
        assert all(np.isfinite(x).all() for x in (*trace.values(),*costs.values()))
        case = measure(costs,trace)
        case.update(raw=old['raw'],prior=mt.digest(new.tobytes()))
        cases[name] = case
        path = args.out/(name+'.npz')
        if verify:
            with np.load(path,allow_pickle=False) as z:
                assert set(z.files)==set(trace)
                for k,v in trace.items():
                    np.testing.assert_array_equal(z[k],v)
            reader.check(name,case,raw,positions,events=mid,trace=trace,costs=costs,
                         emissions=emissions,age=states,new=new,posterior=post)
        else:
            np.savez_compressed(path,**trace)
        print(name,'vs Age, Carry',*(case['groups']['all']['saved'][k] for k in ('Age','Carry')),
              flush=True)
        return ids

    for k,x in texts.items():
        evaluate('Solo-'+k,x,None,np.empty(0,np.int64),np.empty(0,bool))
    for width in (32,256):
        for first in (0,1):
            for kind in f83.wb.KINDS:
                stem = f'{width}-{first}-{kind}'
                ids,rows,old = {},{},{}
                for match in f83.MATCHES:
                    name = match+'-'+stem
                    ids[match] = evaluate(name,*f83.visits(texts,match,width,first,kind))
                    rows[match] = cases[name]
                    old[match] = prior_cases[name]
                for pair in ('SG','SH'):
                    name = pair+'-'+stem
                    paired = f83.control(old,ids,pair)
                    assert paired==previous['pools'][name]
                    prior_pools[name] = paired
                    pools[name] = dict(Within=combine(rows['SS'],rows[pair[1]*2]),
                                       Across=combine(rows[pair],rows[pair[::-1]]))
                if verify:
                    reader.match(stem,pools,previous)
    assert f83.verdicts(prior_cases,prior_pools)==previous['verdicts']
    verdicts = {pair:decision(pair,cases,pools) for pair in ('SG','SH')}
    rates = dict(change=H,reset=H,both=H*H,either=2*H-H*H)
    data = dict(code=mt.digest(Path(__file__).read_bytes()),base=f77.BASE,original=ORIGINAL,
                rates=rates,memory=memory,cases=cases,pools=pools,verdicts=verdicts)
    f77.f76.save(args.out/'summary.json',f77.f76.data_json(data),verify)
    if verify:
        reader.finish(args.out,data)
    for k,v in verdicts.items():
        print(k,{g:y for g,y in v.items() if g!='checks'})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['run','verify','page'])
    for key in ('out','base','original'):
        p.add_argument('--'+key,type=Path,required=True)
    args = p.parse_args()
    if args.action=='page':
        from context_reset_page import render
        render(args)
    else:
        run(args)
