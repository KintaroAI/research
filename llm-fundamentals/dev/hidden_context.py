"""F00077. Predict the next character while marginalizing over the last switch."""
import argparse
import json
import math
from pathlib import Path
from struct import Struct

import numpy as np

import split_trees as f76
from split_trees import mt, passages, pc

BASE = 'f921b617e77734bd219974bfafa4f2f0659a8e56920ca5d0a5e70a4ba5f85e55'
STATE = Struct('<16f')
FIRST = (0.,)*8+(.5,)+(0.,)*8+(.5,)
TREES = ('Detected1','Detected2')
RATES = (256,32)
BUDGET = 3_883_640


def probabilities(blob, rows, batch=1024):
    """One traversal of a packed tree returns all nine nested suffix forecasts.

    rows[:,8] specifies which probability to read out. It does not affect any
    context, its successor counts, or the coefficients for smoothing.
    """
    assert 1<=batch<=1024 and rows.ndim==2 and rows.shape[1]==9
    assert rows.dtype.kind in 'iu' and np.all((rows>=0)&(rows<27))
    out = np.empty((len(rows),9))
    for i in range(0,len(rows),batch):
        use = slice(i,i+batch)
        chunk = rows[use]
        context = np.zeros(len(chunk),np.uint64)
        p = np.full(len(chunk),1./27)
        for depth,keys,starts,words in pc.levels(blob):
            if depth:
                context += chunk[:,8-depth].astype(np.uint64)*27**(depth-1)
            match = pc.lookup(keys,starts,words,context,chunk[:,8])
            if match is not None:
                at,total,distinct,hits = match
                weight = 8.*distinct
                p[at] = (hits+weight*p[at])/(total+weight)
            out[use,depth] = p
    assert np.all((out>0.)&(out<=1.))
    return out


def prior(saved,h):
    """Read the sole persistent state before evaluating the current answer."""
    if saved is None:
        return FIRST
    q = STATE.unpack(saved)
    a,b = q[:8],q[8:]
    x,y = sum(a),sum(b)
    inv = 1./(x+y)
    stay = (1.-h)*inv
    # The switch probability is independent of identity and age. The
    # previous tree masses are also the masses conditional on staying.
    return (h*y*inv,*(z*stay for z in a),h*x*inv,*(z*stay for z in b))


def observe(before,likelihood):
    """Emit observed probability and persist age 1..8 masses conditional on staying."""
    joint = [p*q for p,q in zip(before,likelihood,strict=True)]
    prob = sum(joint)
    # The old age-7 and age-8 paths coincide after one more stay.
    advanced = joint[:7]+[joint[7]+joint[8]]+joint[9:16]+[joint[16]+joint[17]]
    saved = STATE.pack(*(z/prob for z in advanced))
    return prob,saved,joint[0]+joint[9]


def age_filter(emissions,h):
    assert emissions.ndim==3 and emissions.shape[1:]==(2,9)
    assert 0<h<=.5 and np.all((emissions>0.)&(emissions<=1.))
    n = len(emissions)
    states = np.empty((n,18))
    observed = np.empty(n)
    switched = np.empty(n)
    saved = None
    # Arrays are evaluation traces. The next prediction reads only saved.
    # Batch the independent tree likelihood lookups, never filter updates.
    for start in range(0,n,1024):
        items = emissions[start:start+1024].reshape(-1,18).tolist()
        for i,values in enumerate(items,start):
            before = prior(saved,h)
            states[i] = before
            p,saved,changed = observe(before,values)
            observed[i] = p
            switched[i] = changed/p
    assert len(saved)==STATE.size
    assert np.all(states>=0.) and np.all((observed>0.)&(observed<=1.+1e-14))
    assert np.all((switched>=0.)&(switched<=1.+1e-14))
    np.testing.assert_allclose(states.sum(1),1.,atol=1e-14,rtol=0)
    np.testing.assert_allclose(states[1:,0]+states[1:,9],h,atol=1e-14,rtol=0)
    return -np.log2(observed), states.reshape(n,2,9), switched


def evaluate(emissions,rate):
    """No labels, lengths, switch flags or example positions enter this function."""
    cost = -np.log2(emissions[:,:,8])
    pref = passages.filter25.filter_prior(cost,switch=1./rate)
    carry = passages.filter25.mix_loss(cost,pref)
    age,states,after = age_filter(emissions,1./rate)
    assert abs(age[0]-carry[0])<1e-12
    return dict(Carry=carry,Age=age),pref,states,after


def memory(trees):
    sizes = {k:len(trees[k]) for k in TREES}
    images = sum(sizes.values())
    size = images+STATE.size
    assert STATE.size==64 and size<=BUDGET
    return dict(limit=BUDGET,trees=sizes,images=images,prior=STATE.size,
                age=size,carry=images+8,equal=images,expanded_double=images+18*8)


def inputs(folder):
    value = (folder/'summary.json').read_bytes()
    assert mt.digest(value)==BASE
    ref = json.loads(value)
    assert ref['budget']==BUDGET and ref['passed'] and ref['short']
    assert mt.digest(Path(f76.__file__).read_bytes())==ref['script']
    _,probes,meta = mt.corpora()
    assert meta==ref['data']
    images = {}
    for key in (*TREES,'Pooled'):
        blob = (folder/(key+'.bin')).read_bytes()
        assert mt.digest(blob)==ref['trees'][key]['digest']
        pc.validate(blob)
        images[key] = blob
    size = memory(images)
    assert size['carry']==ref['bytes']['Detected'] and len(images['Pooled'])==ref['bytes']['Pooled']
    return ref,probes,images,size


def compare(base,name,ref,raw,emissions,scores,pref):
    assert mt.digest(raw)==ref['raw']
    with np.load(base/(name+'.npz'),allow_pickle=False) as z:
        for j,k in enumerate(TREES):
            np.testing.assert_array_equal(-np.log2(emissions[:,j,8]),z[k])
        for k,tag in [('Pooled','Pooled'),('Equal','DetectedEqual'),('Carry','Detected')]:
            np.testing.assert_array_equal(scores[k],z[tag])
        np.testing.assert_array_equal(pref,z['DetectedPrior'])


def decisions(groups,width):
    def gain(section,key):
        row = groups[section]['scores']
        return row[key]-row['Age']
    carry = gain('all','Carry')
    equal = gain('all','Equal')
    source = {k:gain(k,'Carry') for k in 'SG'}
    overall = min(carry,equal)>=.02 if width==32 else carry>=-.005
    early = gain('first8','Carry')
    return dict(vs_carry=carry,vs_equal=equal,vs_pool=gain('all','Pooled'),
                source=source,first8=early,later=gain('later','Carry'),
                passed=overall and min(source.values())>=-.01,explanation=early>=.05)


def summarize(width,raw,labels,scores,pref,states,posterior):
    # All model predictions are complete. Hidden boundaries are evaluator data.
    pos = np.arange(8,len(raw))
    src = labels[8:]
    since = passages.filter25.ages(labels)[8:]
    post = pos>=width
    p2 = states[:,1].sum(1)
    by_age = states.sum(1)
    reduced = by_age[:,:8].sum(1)
    def row(mask):
        size = int(np.count_nonzero(mask))
        assert size
        def mass(x):
            return float(np.where(src[mask]==1,x[mask],1.-x[mask]).mean())
        return dict(n=size,scores={name:float(x[mask].mean()) for name,x in scores.items()},
                    short=float(reduced[mask].mean()),lags=by_age[mask].mean(0).tolist(),
                    carry_match=mass(pref),age_match=mass(p2),
                    posterior=float(posterior[mask].mean()))
    groups = dict(all=row(pos>=8),S=row(src==0),G=row(src==1),
                  first8=row(post&(since<8)),later=row(post&(since>=8)))
    ages = [dict(start=i,**row(post&(since==i))) for i in range(width)]
    switches = int(np.count_nonzero(since==0))
    flips = {}
    for key,prior2 in [('Carry',pref),('Age',p2)]:
        flips[key]=int(np.count_nonzero(np.diff(prior2>.5)))
    snippets = []
    for boundary in (width,2*width):
        items = []
        for t in range(boundary-8,boundary+24):
            ix = t-8
            items.append(dict(position=t,source='SG'[src[ix]],context=raw[ix:t].decode(),
                              answer=chr(raw[t]),state=states[ix].tolist(),
                              posterior=float(posterior[ix]),prior=float(pref[ix]),
                              scores={k:float(v[ix]) for k,v in scores.items()}))
        snippets.append(dict(start=boundary,items=items))
    return dict(groups=groups,ages=ages,switches=switches,flips=flips,
                decision=decisions(groups,width),snippets=snippets,
                hashes={k:mt.digest(v.tobytes()) for k,v in
                        dict(scores,carry_prior=pref,states=states,posterior=posterior).items()})


def execute(a):
    verify = a.action=='verify'
    a.out.mkdir(exist_ok=True,parents=True)
    if not verify and any(a.out.iterdir()):
        raise FileExistsError('Choose a fresh output folder')
    ref,probes,trees,size = inputs(a.base)
    result = dict(base=BASE,code=mt.digest(Path(__file__).read_bytes()),
                  memory=size,split=ref['split'],cases={},decisions={})
    audit = {}
    if verify:
        from check_hidden_context import recheck, scalar_probabilities
    for width in (256,32):
        for first in 'SG':
            name = str(width)+'-'+first
            original = ref['cases'][name]
            raw,labels = passages.stream(probes,width,first)
            rows = f76.st.samples(raw)
            emissions = np.stack([probabilities(trees[k],rows) for k in TREES],1)
            pool = pc.predict(trees['Pooled'],rows,batch=1024)[0]
            equal = passages.filter25.mix_loss(-np.log2(emissions[:,:,8]),.5)
            if verify:
                audit[name] = {}
                independent,details = scalar_probabilities(probes,raw,labels,trees,width,first,emissions)
                audit[name]['lookup'] = details
            cases,traces = {},{}
            for rate in RATES:
                scores,pref,states,posterior = evaluate(emissions,rate)
                scores.update(Pooled=pool,Equal=equal)
                if rate==256:
                    compare(a.base,name,original,raw,emissions,scores,pref)
                case = summarize(width,raw,labels,scores,pref,states,posterior)
                if rate==256:
                    for key,r in case['groups'].items():
                        assert r['n']==original['lengths'][key]
                        for here,there in [('Pooled','Pooled'),('Equal','DetectedEqual'),('Carry','Detected')]:
                            assert r['scores'][here]==original['groups'][key][there]
                if verify:
                    audit[name][str(rate)] = recheck(raw,width,first,trees,independent,rate,scores,
                                                       pref,states,posterior,case)
                cases[str(rate)] = case
                traces.update({str(rate)+'-'+k:x for k,x in
                              dict(loss=scores['Age'],second=states[:,1].sum(1),
                                   short=states[:,:,:8].sum((1,2))).items()})
                print(name,rate,case['groups']['all']['scores'],case['decision'],flush=True)
            archive = a.out/(name+'.npz')
            if verify:
                with np.load(archive,allow_pickle=False) as store:
                    assert traces.keys()==set(store.files)
                    for k,x in traces.items():
                        np.testing.assert_array_equal(store[k],x)
            else:
                np.savez_compressed(archive,**traces)
            result['cases'][name] = dict(raw=mt.digest(raw),rates=cases)
    for rate in RATES:
        items = [v['rates'][str(rate)]['decision'] for v in result['cases'].values()]
        result['decisions'][str(rate)] = {k:all(x[k] for x in items) for k in ('passed','explanation')}
    payload = f76.data_json(result)
    f76.save(a.out/'summary.json',payload,verify)
    if verify:
        path = a.out/'audit.json'
        f76.save(path,f76.data_json(audit),path.exists())
    print(a.action,result['decisions'],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['run','verify','page'])
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    args = cli.parse_args()
    if args.action=='page':
        from hidden_context_page import render
        render(args.out)
    else:
        execute(args)
