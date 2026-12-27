"""Independent F00077 checks. Raw binary searches and an explicit 18×18 Markov chain."""
from bisect import bisect_left
import math

import numpy as np

from check_packed_branches import SYMBOLS, views


def literal(levels,prefix,symbol,full):
    """Read a packed suffix independently. Preserve a score at every available age."""
    k = 0
    for c in prefix:
        k = k*27+SYMBOLS.index(c)
    y = SYMBOLS.index(symbol)
    p = 1./27
    row = []
    if full:
        all_letters = [p]*27
    for d,(keys,offsets,words) in enumerate(levels):
        query = k%(27**d)
        i = bisect_left(keys,query)
        if i<len(keys) and keys[i]==query:
            answers = words[offsets[i]:offsets[i+1]]
            a = 8*len(answers)
            hit,total = 0,0
            for word in answers:
                n,c = divmod(word,32)
                total += n
                if c==y:
                    hit += n
            p = (hit+a*p)/(total+a)
            if full:
                next_ = [v*a for v in all_letters]
                for word in answers:
                    n,c = divmod(word,32)
                    next_[c] += n
                all_letters = [v/(total+a) for v in next_]
        if full:
            assert abs(math.fsum(all_letters)-1)<1e-12 and abs(all_letters[y]-p)<1e-12
        row.append(p)
    return row


def scalar_probabilities(probes,raw,labels,trees,width,first,emissions):
    real_index = np.arange(len(raw))
    hidden = (real_index//width+int(first=='G'))%2
    np.testing.assert_array_equal(labels,hidden)
    assert len(raw)==131072
    for i,k in enumerate('SG'):
        assert np.frombuffer(raw,np.uint8)[hidden==i].tobytes()==probes[k][:65536]
    assert sum(len(trees[k]) for k in ('Detected1','Detected2'))+16*4==3_883_640
    n = len(raw)-8
    score = np.empty((n,2,9),dtype=np.float64)
    checks = 0
    for j,key in enumerate(('Detected1','Detected2')):
        levels = views(trees[key])
        for i in range(n):
            full = i%512==0 or i in (width-9,width-8,width-7,width)
            score[i,j] = literal(levels,raw[i:i+8],raw[i+8],full)
            checks += int(full)*9
    np.testing.assert_array_equal(score,emissions)
    return score,dict(targets=n,values=int(score.size),normalized=checks)


def chain(prob,rate):
    """Direct 18-state double-precision transition matrix, plus scalar Carry."""
    count = len(prob)
    states = np.zeros((count,18))
    states[0,8] = states[0,17] = .5
    trans = np.zeros((18,18))
    for j in range(18):
        tree,d = divmod(j,9)
        trans[j,9*tree+min(d+1,8)] = (rate-1)/rate
        trans[j,9*(1-tree)] = 1/rate
    np.testing.assert_array_equal(trans.sum(1),1.)
    loss = np.empty(count)
    switched = np.empty(count)
    carry = np.empty(count)
    q = .5
    pref = np.empty(count)
    for i,obs in enumerate(prob.reshape(-1,18)):
        values = states[i]*obs
        total = values.sum()
        loss[i] = -math.log2(total)
        switched[i] = (values[0]+values[9])/total
        if i<count-1:
            states[i+1] = (values/total) @ trans
        pref[i] = q
        a,b = (1-q)*obs[8],q*obs[17]
        carry[i] = -math.log2(a+b)
        q = (a+(rate-1)*b)/(rate*(a+b))
    np.testing.assert_allclose(states.sum(1),1.,atol=1e-13,rtol=0)
    return dict(state=states.reshape(-1,2,9),Age=loss,posterior=switched,Carry=carry,
                prior=pref,Equal=-np.log2(.5*(prob[:,0,8]+prob[:,1,8])))


def mutation(raw,width,trees,rate,prior,states):
    import hidden_context as run
    trials = (8,width-1,width,width+1,width+7,width+8,2*width,2*width+9)
    for t in trials:
        left = raw[:t+19]
        right = left[:t]+bytes(SYMBOLS[(SYMBOLS.index(c)+7)%27] for c in left[t:])
        upto = t-7
        results = []
        for text in (left,right):
            rows = run.f76.st.samples(text)
            emissions = np.stack([run.probabilities(trees[k],rows) for k in run.TREES],1)
            loss,p,w,_ = run.evaluate(emissions,rate)
            alternatives = np.repeat(rows[upto-1:upto],27,axis=0)
            alternatives[:,8] = np.arange(27)
            forecasts = np.stack([run.probabilities(trees[k],alternatives) for k in run.TREES],1)
            mixed = (forecasts*w[upto-1]).sum((1,2))
            np.testing.assert_allclose(forecasts.sum(0),1.,atol=1e-12,rtol=0)
            assert abs(sum(mixed)-1)<1e-12
            assert abs(-math.log2(mixed[rows[upto-1,8]])-loss['Age'][upto-1])<1e-12
            results.append((forecasts,mixed,p[:upto],w[:upto],loss['Age'][:upto-1]))
        for x,y in zip(*results,strict=True):
            np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(results[0][2],prior[:upto])
        np.testing.assert_array_equal(results[0][3],states[:upto])
    return len(trials)


def groups(raw,width,first,rate,scores,pref,states,posterior,case):
    pos = np.arange(8,len(raw))
    label = (pos//width+int(first=='G'))%2
    after = pos>=width
    assert case['switches']==len(raw)//width-1
    def check(indices,ref):
        assert len(indices)==ref['n']
        for col,loss in scores.items():
            assert abs(math.fsum(loss[indices])/len(indices)-ref['scores'][col])<1e-12
        masses = states[indices]
        np.testing.assert_allclose(masses.mean(0).sum(0),ref['lags'],atol=1e-12,rtol=0)
        assert abs(1.-masses[:,:,8].sum(1).mean()-ref['short'])<1e-12
        assert abs(masses[np.arange(len(indices)),label[indices]].sum(1).mean()-ref['age_match'])<1e-12
        assert abs((1.-abs(label[indices]-pref[indices])).mean()-ref['carry_match'])<1e-12
        assert abs(posterior[indices].mean()-ref['posterior'])<1e-12
    masks = dict(all=pos>=8,S=label==0,G=label==1,
                 first8=after&(pos%width<=7),later=after&(pos%width>7))
    for k,mask in masks.items():
        check(np.flatnonzero(mask),case['groups'][k])
    for i in range(width):
        check(np.arange(width+i-8,len(pos),width),case['ages'][i])
    for k,q in [('Carry',pref),('Age',states[:,1].sum(1))]:
        assert sum((q[1:]>.5)!=(q[:-1]>.5))==case['flips'][k]
    for j,snippet in enumerate(case['snippets']):
        assert snippet['start']==(j+1)*width
        for i,entry in enumerate(snippet['items']):
            t = (j+1)*width+i-8
            assert entry['position']==t and entry['source']=='SG'[label[t-8]]
            assert entry['context'].encode()==raw[t-8:t] and ord(entry['answer'])==raw[t]
            assert entry['posterior']==posterior[t-8] and entry['prior']==pref[t-8]
            np.testing.assert_array_equal(entry['state'],states[t-8])
            assert all(entry['scores'][k]==v[t-8] for k,v in scores.items())
    gains = scores['Carry']-scores['Age']
    enough = (gains.mean()>=-.005 if width==256 else gains.mean()>=.02
              and (scores['Equal']-scores['Age']).mean()>=.02)
    protected = min(gains[label==i].mean() for i in (0,1))>=-.01
    assert case['decision']['passed']==bool(enough and protected)
    assert case['decision']['explanation']==bool(gains[masks['first8']].mean()>=.05)
    # Exploratory sensitivity check after seeing the primary results. Artificial
    # seams can produce doubled spaces, impossible within these normalized texts.
    cuts = np.arange(width,len(raw),width)
    spaces = np.array([raw[t-1:t+1].count(b' ') for t in cuts])
    early = gains[(cuts[:,None]-8)+np.arange(8)]
    assert abs(early.mean()-case['decision']['first8'])<1e-12
    return {k:dict(joins=int(use.sum()),saved=float(early[use].mean()),
                   share_of_first8_gain=float(early[use].sum()/early.sum()))
            for k,use in [('both',spaces==2),('one',spaces==1),('neither',spaces==0),
                          ('excluding_double',spaces<2)]}


def recheck(raw,width,first,trees,independent,rate,scores,pref,states,posterior,case):
    direct = chain(independent,rate)
    errors = {k:float(np.max(abs(direct[k]-measured))) for k,measured in
              dict(Age=scores['Age'],Carry=scores['Carry'],Equal=scores['Equal'],prior=pref,
                   state=states,posterior=posterior).items()}
    assert max(errors[k] for k in ('Carry','prior','Equal'))<1e-10,errors
    assert max(errors.values())<.0001,errors
    sensitivity = groups(raw,width,first,rate,scores,pref,states,posterior,case)
    mutations = mutation(raw,width,trees,rate,pref,states)
    return dict(maximum_error=errors,
                mean_loss_difference=float(abs(scores['Age'].mean()-direct['Age'].mean())),
                mutations=mutations,exploratory=sensitivity)
