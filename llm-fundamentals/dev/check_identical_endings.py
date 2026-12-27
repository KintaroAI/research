"""Independent scalar filtering, literal-history grouping and causal checks for F00070."""
from collections import Counter, defaultdict
import math

import numpy as np
import torch

from check_private_transformers import Triangular

LETTERS = b' abcdefghijklmnopqrstuvwxyz'


def alignment(raw, probes, width, first):
    # At even block numbers the stream presents the first source.
    position = np.arange(len(raw))
    block = position//width
    label = (block + int(first=='G'))%2
    offset = block//2*width + position%width
    for j,k in enumerate('SG'):
        observed = np.frombuffer(raw,dtype=np.uint8)[label==j]
        assert observed.tobytes()==probes[k][:65536]
        np.testing.assert_array_equal(offset[label==j],np.arange(65536))
    return label[8:], position[8:]%width


def scalar(costs,labels,values):
    w = .5
    priors = []
    for left,right in costs.tolist():
        priors.append(w)
        old = (1.-w)*math.exp2(-left)
        end = w*math.exp2(-right)
        w = (255.*end+old)/(256.*(old+end))
    w = np.array(priors)
    observed = np.exp2(-costs)
    expected = dict(S4=costs[:,0],G4=costs[:,1],prior=w,
                    Equal=-np.log2(observed.mean(1)),
                    Hard=np.where(w>.5,costs[:,1],costs[:,0]),
                    Filter=-np.log2(observed[:,0]*(1.-w)+observed[:,1]*w),
                    Labeled=np.choose(labels,costs.T))
    biggest = max(float(abs(x-values[k]).max()) for k,x in expected.items())
    assert biggest<1e-10
    return biggest


def literal(raw,raw_train,labels,age,values,result):
    matches = {k:defaultdict(list) for k in 'SG'}
    for i, source in enumerate(labels):
        if age[i]>=8:
            matches['SG'[source]][raw[i:i+8]].append(i)
    common = set(matches['S']) & set(matches['G'])
    assert len(common)==result['matched']
    chosen = common | {e['history'].encode() for e in result['examples']}
    training = {k:{key:Counter() for key in chosen} for k in 'SG'}
    for k in 'SG':
        text = raw_train[k]
        for i in range(8,len(text)):
            counts = training[k].get(text[i-8:i])
            if counts is not None:
                counts[chr(text[i])] += 1
    groups = dict(conflict=[],compatible=[])
    for h in common:
        s,g = (set(training[k][h]) for k in 'SG')
        if s and g:
            if not s&g:
                groups['conflict'].append(h)
            if s==g:
                groups['compatible'].append(h)
    sensitivity = {}
    for group,words in groups.items():
        ref = result[group]
        assert ref['histories']==len(words)
        for k in 'SG':
            assert sum(len(matches[k][h]) for h in words)==ref[k]['n']
            for name,x in values.items():
                by_history = [sum(float(x[i]) for i in matches[k][h])/len(matches[k][h]) for h in words]
                assert abs(math.fsum(by_history)/len(words)-ref[k][name])<1e-12
        for name,x in ref['mean'].items():
            assert x==(ref['S'][name]+ref['G'][name])/2
        # Descriptive post-hoc sensitivity of the original matched mean.
        # No change to group membership, model selection or decision.
        gain = values['Equal']-values['Filter']
        delta = np.array([.5*sum(gain[matches[k][h]].mean() for k in 'SG') for h in sorted(words)])
        assert abs(delta.mean()-(ref['mean']['Equal']-ref['mean']['Filter']))<1e-12
        sensitivity[group] = dict(wins=int((delta>0).sum()),ties=int((delta==0).sum()),
                                  median=float(np.median(delta)),
                                  without_best=float((delta.sum()-delta.max())/(len(delta)-1)))
    for example in result['examples']:
        h = example['history'].encode()
        for k in 'SG':
            assert example['training'][k]==training[k][h]
            indices = matches[k][h]
            if not indices:
                assert k not in example['observations']
                continue
            record = example['observations'][k]
            assert record['position']==indices[0]+8 and record['occurrences']==len(indices)
            assert raw[record['position']]==ord(record['answer'])
            assert record['trace'][-1]==record['prior']==values['prior'][indices[0]]
    for name, limit in [('conflict',4),('compatible',2)]:
        earliest = sorted(groups[name],key=lambda h:min(matches[k][h][0] for k in 'SG'))[:limit]
        assert [e['history'].encode() for e in result['examples'] if e['group']==name] == earliest
    return {k:len(v) for k,v in groups.items()},sensitivity


@torch.inference_mode()
def replay(raw,banks,table,costs,values,width,result):
    # Read keys by hand and reconstruct the full triangular attention block.
    import identical_endings as exp
    n = len(banks[0])
    model = Triangular(banks[0][0]).eval()
    positions = list(np.linspace(8,len(raw)-1,64,dtype=int))
    positions += [width+j for j in (-1,0,1,7,8,9)]
    cases = {o['position']:(e,o) for e in result['examples'] for o in e['observations'].values()}
    positions = sorted(set(positions+list(cases)))
    error = 0.
    for t in positions:
        history = [LETTERS.index(c) for c in raw[t-8:t]]
        key = 0
        for c in history[-4:]:
            key = key*27+c
        which = int(table[key])//(20000//n)
        y = LETTERS.index(raw[t])
        for j,weights in enumerate(banks):
            model.install(weights[which])
            logits = model(torch.tensor([history]))[0,-1]
            predicted = logits.double().softmax(0).numpy()
            error = max(error,abs(-math.log2(predicted[y])-costs[t-8,j]))
            if t in cases:
                example,record = cases[t]
                assert example['model']==which
                assert abs(sum(record['distribution'])-1.) < 1e-12
                np.testing.assert_allclose(predicted,example['banks'][j],rtol=0,atol=2e-5)
                assert abs(-math.log2(record['distribution'][y])-values['Filter'][t-8]) < 1e-12
    assert error<.0002
    # Change the answer and every later character in a bounded prefix. Last
    # available branch distributions and priors must remain bitwise identical.
    trials = [8,width-1,width,width+1,width+8,2*width+17]
    for t in trials:
        left = raw[:t+17]
        right = left[:t]+bytes([LETTERS[(LETTERS.index(v)+1)%27] for v in left[t:]])
        checked = []
        for text in (left,right):
            samples = exp.f42.samples(text)
            costs27 = exp.forecast(samples[:,:8],table,banks)
            observed = exp.observed(costs27,samples[:,8])
            d = exp.predict(observed)
            checked.append((costs27[:t-7], d['prior'][:t-7]))
        for x,y in zip(*checked,strict=True):
            np.testing.assert_array_equal(x,y)
        np.testing.assert_allclose(checked[0][1],values['prior'][:t-7],rtol=0,atol=1e-6)
    return dict(positions=len(positions),max_error=error,mutations=len(trials))


def audit(raw,probes,raw_train,width,first,banks,table,costs,values,result):
    labels,age = alignment(raw,probes,width,first)
    assert len(labels)==len(costs)==131064 and int(sum(age==0))==result['switches']
    delta = scalar(costs,labels,values)
    masks = dict(all=np.ones(len(age),bool), S=labels==0,G=labels==1,
                 early=age<8,later=(np.arange(len(age))+8>=width)&(age>=8))
    for key, mask in masks.items():
        group = result['overall'][key]
        assert mask.sum()==group['n']
        for name,scores in values.items():
            assert abs(math.fsum(scores[mask])/group['n']-group[name])<1e-12
    groups, sensitivity = literal(raw,raw_train,labels,age,values,result)
    checked = replay(raw,banks,table,costs,values,width,result)
    return dict(scored=len(costs),filter_max_error=delta,groups=groups,decoder=checked,
                exploratory=sensitivity)
