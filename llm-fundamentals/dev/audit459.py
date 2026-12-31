"""F459. Reconstruct per-query decisions and scored distributions on CPU."""
from pathlib import Path
import sys
import json
import numpy as np
from audit257 import digest


def check_ordinary(d,x,lex):
    flag = lex['labels']>0
    for i,row in enumerate(x):
        left,right = d['offsets'][i:i+2]
        slots = d['slots'][left:right]
        keys = d['keys'][left:right]
        index = [j for j in range(24,16384-56) if flag[row[j]] and lex['complete'][row[j+1]]]
        np.testing.assert_array_equal(index,slots)
        for j,p in enumerate(range(16384-128,16384)):
            sim = np.sum(keys*d['queries'][i,j],axis=1)
            for a,b,where,cos,count in [(512,16384,'pos','r','remote'),(56,511,'local','l','near')]:
                eligible = np.flatnonzero((p-slots>=a)&(p-slots<=b))
                assert len(eligible)==d[count][i,j]
                ix = eligible[np.argmax(sim[eligible])] if len(eligible) else None
                assert d[where][i,j]==(slots[ix] if ix is not None else -1)
                assert d[cos][i,j]==(sim[ix] if ix is not None else -2.)
            w = (0. if d['pos'][i,j]<0 else 1. if d['local'][i,j]<0 else
                 1./(1.+np.exp((d['l'][i,j]-d['r'][i,j])/.07)))
            assert abs(w-d['w'][i,j])<1.e-12
        truth = row[-128:]
        np.testing.assert_array_equal(d['target'][i],truth)
        bits = d['raw'][i].view('u2').astype('u4') << 16
        z = bits.view('f4').astype('f8')
        probs = np.exp(z-z.max(2,keepdims=True))
        a,b = probs/probs.sum(2,keepdims=True)
        m,k = [p[:,flag].sum(1,keepdims=True) for p in [a,b]]
        np.testing.assert_allclose(m[:,0],d['mass'][i],rtol=1.e-10)
        w = d['w'][i,:,None]
        raw = a*(1-w)+b*w
        typed = a.copy()
        typed[:,flag] = (a*(1-w)+b*w*(m/k))[:,flag]
        picks = np.where(m>=.1,typed,a)
        for j,p in enumerate([a,b,raw,typed,picks]):
            np.testing.assert_allclose(p.sum(1),1.,atol=1e-10)
            np.testing.assert_allclose(-np.log2(p[np.arange(len(p)),truth]),d['loss'][i,:,j],atol=1.e-9)
            np.testing.assert_array_equal(p.argmax(1),d['top'][i,:,j])


def main(out,f257,f441,f452):
    scores = json.loads((out/'verified.json').read_text())
    assert scores==json.loads((out/'scores.json').read_text())
    assert scores['raw']==digest(out/'outputs.npz') and scores['setup']==digest(out/'setup.json')
    x = np.memmap(f257/'report.bin',mode='r',dtype='<u2',shape=(120,16385))
    lex = dict(np.load(f441/'pairs.npz'))
    d = dict(np.load(out/'outputs.npz'))
    check_ordinary(d,x,lex)
    inside = lex['labels'][x[:,-128:]]>0
    assert inside.sum()==scores['inside']
    assert (d['mass']>=.1).sum()==scores['triggers']
    assert ((d['mass']>=.1)&inside).sum()==scores['possible']
    assert len(d['keys'])==scores['records']
    assert d['remote'].sum()==scores['remote'] and d['near'].sum()==scores['near']
    assert ((d['mass']>=.1)*(d['remote']+d['near'])).sum()==scores['chosen']
    anchor = np.load(f452/'outputs.npz')
    methods = ['Recent','Copy','Relative','Typed','Selective']
    for label,row in scores['paired'].items():
        base = label+'_'
        m = d[base+'mass'][:,:,None]
        assert (m>=.1).sum()==row['triggers']
        r,c,f = [2.**anchor[base+k] for k in methods[:3]]
        w = anchor[base+'Relative_weight'][:,None,None]
        y = r*(1-w)+(m/d[base+'other'][:,:,None])*c*w
        for k,p in zip(methods,[r,c,f,y,np.where(m>=.10,y,r)]):
            np.testing.assert_allclose(np.log2(p),d[base+k],atol=1e-9)
            win = (p[:,0,0]>p[:,0,1])&(p[:,1,0]<p[:,1,1])
            assert win.sum()==row[k]
    freq = np.zeros((5000,120))
    np.add.at(freq,(np.arange(5000)[:,None],np.random.default_rng(4591).integers(120,size=(5000,120))),1)
    for j,k in enumerate(methods):
        rec = scores['report'][k]
        losses = d['loss'][:,:,j]
        delta = losses-d['loss'][:,:,0]
        assert rec['bits']==losses.mean() and rec['harmed']==(delta>2).sum()
        assert rec['correct']==(d['top'][:,:,j]==d['target']).sum()
        assert rec['tail']==np.percentile(delta.clip(min=0),99) and rec['maximum']==delta.max()
        for name,mask in [('names',inside),('overall',np.ones_like(inside)),('other',~inside)]:
            samples = (freq@(delta*mask).sum(1))/(freq@mask.sum(1))
            np.testing.assert_allclose(rec[name],[delta[mask].mean(),*np.percentile(samples,[2.5,97.5])],atol=1e-12)
        keep = all(row[k]*10>=row['Recent' if name.startswith('Lead') else 'Copy']*9
                   for name,row in scores['paired'].items())
        assert keep==rec['keep']
        good = keep and (j!=4 or scores['triggers']<=.15*inside.size)
        passes = [good and rec['overall'][h]<=.002 and rec['names'][h]<=.05 for h in (0,2)]
        assert rec['decision']==('reference' if j<2 else ['negative','inconclusive','success'][sum(passes)])
    assert scores['decision']==scores['report']['Typed']['decision']
    print('CPU verified every source, score, mixture, recall count, confidence bound and verdict.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
