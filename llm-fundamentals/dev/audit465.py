"""F465. Recreate training examples, permissions, forecast ranks and gates on CPU."""
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest

COUNT = 4096


def audit_inputs(f257,f446,lex,training):
    text = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    p = np.load(f446/'LearnedResume-train.npz')
    eligible = np.flatnonzero((p['target']>=1024)&(p['gap']+p['b']-p['a']>512)&
                              (lex['labels'][text[p['b']]]!=0))
    np.testing.assert_array_equal(eligible[:COUNT],training['picked'])
    def episodes():
        for gap in [True,False]:
            for j in eligible[:COUNT]:
                a,b,cut,start,delay,left = [p[k][j] for k in ['a','b','cut','start','gap','left']]
                x = text[start:start+left]
                h = text[start+left:start+left+delay]
                before,after = text[a-128:cut],text[cut:b+1]
                yield np.r_[x,before,h,after] if gap else np.r_[x,h,before,after]
        i = 0
        for s in range(305000000,len(text)-4097,4097):
            cand = np.flatnonzero(lex['labels'][text[s+2048:s+4097]])
            if len(cand):
                assert s==training['plain'][i]
                yield text[s:s+2049+cand[0]]
                i += 1
                if i==COUNT:
                    return
    cursor = 0
    for i,x in enumerate(episodes()):
        assert x[-1]==training['y'][i] and len(x)-1==training['end'][i]
        prefix = x[:-1]
        ix = np.arange(24,len(prefix)-56)
        valid = ix[(lex['labels'][prefix[ix]]>0)&lex['complete'][prefix[ix+1]]]
        n = int((valid<len(prefix)-512).sum())
        m = len(valid)
        block = slice(cursor,cursor+m)
        np.testing.assert_array_equal(training['slots'][block],valid)
        sim = training['sim'][block]
        cursor += m
        a = valid[sim[:n].argmax()] if n else -1
        far = float(sim[:n].max()) if n else -2.
        close = float(sim[n:].max()) if n<m else -2.
        weight = 0. if not n else 1. if n==m else 1./(1.+np.exp((close-far)/.07))
        assert training['addr'][i]==a
        np.testing.assert_allclose(training['log'][i],[weight,far,close,n,m],atol=1e-12)
        recent = prefix[-1024:]
        copied = recent if a<0 else np.r_[recent[:-81],prefix[a-24:a+25],recent[-32:]]
        np.testing.assert_array_equal(training['inputs'][i],np.stack((recent,copied)))
    assert i==3*COUNT-1 and cursor==len(training['slots'])


def inspect(bits,w,mask):
    z = (bits.view('u2').astype('u4')<<16).view('f4').astype('f8')
    p = np.exp(z-z.max(2,keepdims=True))
    a,b = p/p.sum(2,keepdims=True)
    f = []
    def describe(x):
        s = x[:,mask].sum(1)
        q = x[:,mask]/s[:,None]
        order = np.sort(q,axis=1)
        f.extend([order[:,-1],order[:,-1]-order[:,-2],(-q*np.log(q)).sum(1)/np.log(mask.sum()),
                  (q*q).sum(1),np.log(s)])
        return q
    u,v = describe(a),describe(b)
    ix = np.arange(len(w))
    f.extend([u[ix,v.argmax(1)],v[ix,u.argmax(1)],(u*v).sum(1),abs(u-v).sum(1)/2,
              u.argmax(1)==v.argmax(1),w])
    c = a.copy()
    c[:,mask] = v*a[:,mask].sum(1,keepdims=True)
    return a,c,np.stack(f,1)


def interval(values,mask=None):
    y = values.sum(1)
    den = mask.sum(1) if mask is not None else np.ones(len(y))
    take = np.random.default_rng(4591 if mask is not None else 4621).integers(len(y),size=(5000,len(y)))
    s = y[take].sum(1)/den[take].sum(1)
    return [y.sum()/den.sum(),*np.percentile(s,[2.5,97.5])]


def same(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-9,rtol=1.e-9)


def recount(out,f257,f441,f452,f459,f462,f446):
    s = load(out/'verified.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    assert s['raw']==digest(out/'outputs.npz') and s['training']==digest(out/'training.npz')
    data = dict(np.load(out/'training.npz'))
    tests = dict(np.load(out/'outputs.npz'))
    lex = dict(np.load(f441/'pairs.npz'))
    audit_inputs(f257,f446,lex,data)
    mask = lex['labels']>0
    cap = 1-2**(-.04)
    for i in range(0,len(data['y']),64):
        sl = slice(i,i+64)
        w = data['log'][sl,0]
        y = data['y'][sl]
        a,c,x = inspect(data['raw'][sl].transpose(1,0,2),w,mask)
        same(data['x'][sl],x)
        for j,b in enumerate([np.minimum(w,cap),w]):
            q = (1-b[:,None])*a+b[:,None]*c
            same(q[np.arange(len(y)),y],data['prob'][sl,j])
    same(data['center'],data['x'].mean(0))
    same(data['spread'],np.maximum(data['x'].std(0),1e-6))
    pairs,history,base = [np.load(d/'outputs.npz') for d in (f452,f459,f462)]
    priors = ['Ten','One','Half']
    ordinary = history['target']
    labels = mask[ordinary]
    for label in ['ordinary','Lead4096','Gap4096','Lead16384','Gap16384']:
        normal = label=='ordinary'
        if normal:
            z = history['raw'].transpose(1,0,2,3).reshape(2,-1,10000)
            weights = history['w'].ravel()
            truth = ordinary.ravel()
        else:
            z = base[label+'_raw']
            weights = pairs[label+'_Relative_weight'].repeat(2)
            truth = pairs['tgt'].ravel()
        for i in range(0,len(truth),64):
            sl = slice(i,i+64)
            y = truth[sl].astype('i8')
            w = weights[sl]
            a,c,x = inspect(z[:,sl],w,mask)
            same(tests[label+'_features'][sl],x)
            x = (x-data['center'])/data['spread']
            for k in priors:
                h = np.tanh(x@data[k+'_0.weight'].T+data[k+'_0.bias'])
                u = 1./(1.+np.exp(-(h@data[k+'_2.weight'].T+data[k+'_2.bias'])))
                same(tests[label+'_permit'+k][sl],u[:,0])
                for name in [k,k+'Shift']:
                    mult = tests[label+'_permit'+name][sl]
                    ix = np.arange(len(y))
                    weight = (np.minimum(w,cap)*(1-mult)+w*mult)[:,None]
                    p = np.where(mask,(1-weight)*a+weight*c,a)
                    valid = p[ix,y]
                    ans = tests[label+'_'+name][sl]
                    same(-np.log2(valid),ans[:,0])
                    alt = y if normal else y[ix^1]
                    np.testing.assert_array_equal(ans[:,2],valid>p[ix,alt])
                    rank = (p>valid[:,None]).sum(1)+1
                    rank += ((p==valid[:,None])&(np.arange(10000)<y[:,None])).sum(1)
                    np.testing.assert_array_equal(ans[:,1],rank)
        origin = base[label][0].reshape(-1,3)
        for k in priors:
            same(tests[label+'_permit'+k+'Shift'],np.roll(tests[label+'_permit'+k],len(truth)//2))
            for name in [k,k+'Shift']:
                table = s[k][name]
                row = tests[label+'_'+name]
                if normal:
                    diff = (row[:,0]-origin[:,0]).reshape(labels.shape)
                    same(table['normal']['overall'],interval(diff,np.ones_like(labels)))
                    same(table['normal']['names'],interval(labels*diff,labels))
                    assert table['harmed']==(diff>2).sum()
                else:
                    v = table['panel'][label]
                    assert v['one']==(row[:,1]==1).sum() and v['ten']==(row[:,1]<=10).sum()
                    assert v['strict']==row[:,2].reshape(-1,2).all(1).sum()
                    reference = base[label][int(label.startswith('Gap'))]
                    assert v['reference']==reference[:,2].reshape(-1,2).all(1).sum()
                    same(v['gain'],interval((origin[:,0]-row[:,0]).reshape(-1,2)/2))
                    delta = (row[:,1]==1).astype(int)-(origin[:,1]==1)
                    same(v['extra'],interval(delta.reshape(-1,2)*384))
    def status(ok,bound):
        if not ok:
            return 'negative'
        return 'success' if bound else 'inconclusive'
    for k in priors:
        result = s[k][k]
        benefit = (tests['ordinary_'+k+'Shift'][:,0]-tests['ordinary_'+k][:,0]).reshape(labels.shape)
        adv = interval(benefit*labels,labels)
        same(adv,s[k]['advantage'])
        panel = result['panel']
        ok = all(v['strict']>=.9*v['reference'] for v in panel.values())
        a,b = [result['normal'][key] for key in ('overall','names')]
        g,l,t = panel['Gap4096']['gain'],panel['Lead4096']['gain'],panel['Gap4096']['extra']
        ok &= a[0]<=.002 and b[0]<=.05 and g[0]>=.25 and l[0]>=-.05 and t[0]>=20
        ci = a[2]<=.002 and b[2]<=.05 and g[1]>0 and l[1]>=-.05 and t[1]>0
        assert s[k]['gates']==dict(primary=status(ok,ci),personal=status(adv[0]>=.005,adv[1]>0))
    assert s['decision']==s['Ten']['gates']['primary']
    print('Reconstructed every training input, emitted mixture, rank, bound and decision on CPU.')


if __name__=='__main__':
    recount(*map(Path,sys.argv[1:]))
