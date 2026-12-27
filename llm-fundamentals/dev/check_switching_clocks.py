"""Independent scalar probability and literal text checks for F00073."""
from collections import Counter, defaultdict
import math

import numpy as np
import torch

from check_private_transformers import Triangular

ABC = b' abcdefghijklmnopqrstuvwxyz'
NAMES = ['Slow','Fast','Equal','Average','Adaptive']


def physical(mode, first, raw, probes, hidden, spans, info):
    """Recover which source was visible and how long since it changed."""
    change = np.flatnonzero(hidden[:-1]!=hidden[1:])+1
    starts = np.r_[0,change]
    sizes = np.diff(np.r_[starts,len(raw)])
    labels = (np.arange(len(sizes))+int(first=='G'))%2
    assert list(zip(labels,sizes))==spans
    assert len(change)==info['switches']
    for i,k in enumerate('SG'):
        assert np.frombuffer(raw,np.uint8)[hidden==i].tobytes()==probes[k][:65536]
        at = 0
        for j in range(4):
            w = int(mode) if mode.isnumeric() else (256,32)[(j+(mode=='short'))%2]
            parts = sizes[(labels==i)&(starts//32768==j)]
            assert len(parts)*w==sum(parts)==16384
            if mode.isnumeric():
                assert set(parts)=={w}
            else:
                assert np.all((parts!=w)&(parts>=w//2)&(parts<=w*3//2))
                assert Counter(parts)==Counter(2*w-parts)
                rng = np.random.default_rng(2773+2*j+i)
                offsets = rng.integers(1,w//2+1,len(parts)//2)
                expect = rng.permutation(np.concatenate((w-offsets,w+offsets)))
                np.testing.assert_array_equal(expect,parts)
            at += sum(parts)
        assert at==65536
    for j,entry in enumerate(info['stretches']):
        lens = sizes[starts//32768==j]
        assert len(lens)==entry['visits'] and sum(lens)==32768
        assert min(lens)==entry['shortest'] and max(lens)==entry['longest']
        assert lens.mean()==entry['mean']
    ages = np.concatenate([np.arange(n) for n in sizes])
    return hidden[8:],ages[8:],int(sizes[0])


def scalar(costs, losses, priors, w):
    """Compute directly in probability space, tracker updated on observed answers."""
    p = q = .5
    s = f = e = 1/3
    estimates = np.empty((len(costs),13))
    for i,(left,right) in enumerate(costs.tolist()):
        old,new = math.exp2(-left),math.exp2(-right)
        slow = old*(1-p)+new*p
        fast = old*(1-q)+new*q
        equal = (old+new)/2
        mix = s*slow+f*fast+e*equal
        # Compare whole probabilities rather than fitting one equivalent selector.
        estimates[i] = (s,f,e,p,q,.5,(p+q+.5)/3,s*p+f*q+.5*e,
                        slow,fast,equal,(slow+fast+equal)/3,mix)
        p = (old*(1-p)+255*new*p)/(256*slow)
        q = (old*(1-q)+31*new*q)/(32*fast)
        s = (1023*s*slow/mix+1/3)/1024
        f = (1023*f*fast/mix+1/3)/1024
        e = (1023*e*equal/mix+1/3)/1024
    estimates[:,8:] = -np.log2(estimates[:,8:])
    expected = np.column_stack([w]+[x[k] for x in (priors,losses) for k in NAMES])
    error = abs(expected-estimates).max(0)
    assert max(error)<1e-10
    # At all prefixes, compare the mixture with the path staying at each rate.
    # A uniform redraw can choose the original rate again.
    bits = math.log2(3)-np.arange(len(costs))*math.log2((1023+1/3)/1024)
    gaps = np.cumsum(estimates[:,12,None]-estimates[:,8:11],axis=0)
    assert np.all(gaps<=bits[:,None]+1e-7)
    return dict(max_clock=float(max(error[:3])),max_prior=float(max(error[3:8])),
                max_loss=float(max(error[8:])),min_bound_slack=float((bits[:,None]-gaps).min()),
                final_excess=float(gaps[-1].max()/len(costs)),prefixes=len(bits))


def grouping(train,raw,labels,age,first_stop,losses,priors,w,info):
    pos = np.arange(8,len(raw))
    for j,data in enumerate(info['timeline']):
        mask = (pos>=512*j)&(pos<512*(j+1))
        assert data['n']==mask.sum() and data['start']==512*j
        assert data['stories']==sum(labels[mask].tolist())
        assert data['switches']==sum((age[mask]==0).tolist())
        np.testing.assert_allclose(w[mask].mean(0),data['clock'],rtol=0,atol=1e-12)
        np.testing.assert_allclose([losses[k][mask].mean() for k in NAMES],data['scores'],
                                   rtol=0,atol=1e-12)
    def check(indices, entry):
        assert entry['n']==len(indices)
        for k in NAMES:
            assert abs(math.fsum(losses[k][indices])/len(indices)-entry['scores'][k])<1e-12
            truth = 1.-abs(priors[k][indices]-labels[indices])
            assert abs(truth.mean()-entry['alignment'][k])<1e-12
        for j in range(3):
            assert abs(math.fsum(w[indices,j])/len(indices)-entry['clock'][j])<1e-12
        assert entry['best']==min(NAMES[:3],key=entry['scores'].get)
    after = pos>=first_stop
    masks = dict(all=np.ones(len(pos),bool),S=labels==0,G=labels==1,
                 early=after&(age<8),later=after&(age>=8))
    edges = np.array([0,1,4,8,16,32,64,128])
    bucket = edges[np.searchsorted(edges,age,side='right')-1]
    for lo in np.unique(bucket[after]):
        masks[str(lo)] = after&(bucket==lo)
    assert masks.keys()==info['groups'].keys()
    for key,mask in masks.items():
        check(np.flatnonzero(mask),info['groups'][key])
    best = 0.
    for j,row in enumerate(info['stretches']):
        ix = np.flatnonzero((pos>=32768*j)&(pos<32768*(j+1)))
        check(ix,row)
        best += min(math.fsum(losses[k][ix]) for k in NAMES[:3])
    assert abs(best/len(pos)-info['hindsight'])<1e-12

    # Training answer sets and full-context matches with literal byte strings.
    visits = {k:defaultdict(list) for k in 'SG'}
    for i in np.flatnonzero(age>=8):
        visits['SG'[labels[i]]][raw[i:i+8]].append(i)
    seen = set(visits['S'])&set(visits['G'])
    answers = {k:{h:set() for h in seen} for k in 'SG'}
    for k in 'SG':
        text = train[k]
        for j in range(8,len(text)):
            s = answers[k].get(text[j-8:j])
            if s is not None:
                s.add(text[j])
    conflict = [h for h in seen if answers['S'][h] and answers['G'][h]
                and answers['S'][h].isdisjoint(answers['G'][h])]
    ref = info['conflict']
    assert len(conflict)==ref['histories']
    for k in 'SG':
        assert sum(len(visits[k][h]) for h in conflict)==ref[k]['n']
        for name in NAMES:
            means = [losses[name][visits[k][h]].mean() for h in conflict]
            assert abs(math.fsum(means)/len(means)-ref[k]['scores'][name])<1e-12
    for name in NAMES:
        assert ref['mean'][name]==sum(ref[k]['scores'][name] for k in 'SG')/2
    return dict(distinct=len(conflict),intact=int(np.count_nonzero(age>=8)))


@torch.inference_mode()
def triangular(raw,stop,table,banks,costs,priors,w):
    import switching_clocks as exp
    model = Triangular(banks[0][0]).eval()
    points = sorted(set(np.linspace(8,len(raw)-1,48,dtype=int))|
                    {i+j for i in (stop,32768,65536,98304) for j in (-1,0,1,7,8)})
    worst = 0.
    for i in points:
        history = [ABC.index(c) for c in raw[i-8:i]]
        address = sum(27**j*v for j,v in enumerate(history[-4:][::-1]))
        for j,weights in enumerate(banks):
            model.install(weights[int(table[address])])
            p = model(torch.tensor([history]))[0,-1].double().softmax(0)[ABC.index(raw[i])]
            worst = max(worst,abs(-math.log2(p)-float(costs[i-8,j])))
    assert worst<.0002
    # Replace every symbol from the current target onward within bounded prefixes.
    tests = [8,stop-1,stop,stop+1,stop+8,2*stop+1]
    for t in tests:
        a = raw[:t+31]
        b = a[:t]+bytes(ABC[(ABC.index(c)+11)%27] for c in a[t:])
        results = []
        end = t-7
        for branch in (a,b):
            samples = exp.f42.samples(branch)
            forecasts = exp.f70.forecast(samples[:,:8],table,banks)
            observed = exp.f70.observed(forecasts,samples[:,8])
            _,prior,weights = exp.predict(observed)
            results.append([forecasts[:end],weights[:end]]+[prior[k][:end] for k in NAMES])
        for x,y in zip(*results,strict=True):
            np.testing.assert_array_equal(x,y)
        np.testing.assert_allclose(results[0][1],w[:end],atol=2e-6,rtol=0)
        for k,prior in zip(NAMES,results[0][2:],strict=True):
            np.testing.assert_allclose(prior,priors[k][:end],atol=2e-6,rtol=0)
    return dict(positions=len(points),max_error=worst,mutations=len(tests))


def audit(mode,first,raw,probes,hidden,spans,costs,losses,priors,w,info,raw_train,table,banks):
    labels,age,stop = physical(mode,first,raw,probes,hidden,spans,info)
    assert len(labels)==len(costs)==131064
    direct = scalar(costs,losses,priors,w)
    groups = grouping(raw_train,raw,labels,age,stop,losses,priors,w,info)
    neural = triangular(raw,stop,table,banks,costs,priors,w)
    return dict(scored=len(costs),scalar=direct,decoder=neural,groups=groups)
