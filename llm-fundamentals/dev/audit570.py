"""F570. Independent counter replay and posterior likelihood checks."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest
from audit569 import near,eq

H=16384


def reconstruct(x,start,n,h=H):
    words=x.tolist()
    left=start-h
    table=Counter(words[left:start])
    trans=defaultdict(Counter)
    prior=Counter()
    for i in range(left,start):
        trans[words[i-1]][words[i]]+=1
        prior[words[i-1]]+=1
    result=np.empty((n,4),dtype='i4')
    for i in range(start,start+n):
        u,v=words[i-1:i+1]
        result[i-start]=table[v],prior[u],trans[u][v],len(trans[u])
        a,b=words[i-h-1:i-h+1]
        prior[a]-=1
        table[b]-=1
        trans[a][b]-=1
        if trans[a][b]==0:
            del trans[a][b]
        prior[u]+=1
        table[v]+=1
        trans[u][v]+=1
    return result


def posterior(base,q,classes):
    weights=np.array([0,1/1024,1/128,1/16,.25,.5])
    result=base.copy()
    for j in range(1,5):
        ids=classes==j
        if not ids.any():
            continue
        ratio=np.exp2(base[ids])*q[ids]
        log=np.log2(1+(ratio[:,None]-1)*weights)
        paths=log.cumsum(0)+np.log2([.95]+[.01]*5)
        total=np.logaddexp2.reduce(paths,1)
        result[ids]-=np.diff(total,prepend=0.)
    assert (result-base).cumsum().max()<=-4*np.log2(.95)+1.e-6
    assert (result-base).max()<=1.000001
    return result


def annotate(x,start,n,pieces,plays):
    import re
    text=b''.join(pieces[i] for i in x)
    speaker=np.zeros(len(text),bool)
    if plays:
        for line in re.finditer(rb'^[^\n]*:[ \t\r]*$',text,flags=re.M):
            speaker[line.start():line.end()]=True
    a=sum(len(pieces[i]) for i in x[:start])
    out=[]
    for i in x[start:start+n]:
        y=pieces[i]
        b=a+len(y)
        if speaker[b-1]:
            label=1
        elif not re.search(rb'[a-zA-Z]',y):
            label=2
        elif re.fullmatch(rb' ?[a-zA-Z]{3,}',y) and not text[b:b+1].isalpha() and (
                y.startswith(b' ') or not text[a-1:a].isalpha()):
            label=3
        else:
            label=4
        out.append(label)
        a=b
    return np.array(out)


def audit(out,root):
    from recsa_tape_data import streams
    data,_=streams(root,False)
    pieces=list(map(bytes.fromhex,load(root/'exp_00257/001_corpus/pieces.json')))
    info=load(out/'verified.json')
    assert info==load(out/'scores.json') and info['setup']==digest(out/'setup.json')
    for i,tag in enumerate(('Stories','Plays')):
        assert digest(out/(tag+'.npz'))==info['files'][tag]
        r=dict(np.load(out/(tag+'.npz')))
        p=np.load(root/'exp_00567/001_tape'/(tag+'.npz'))['Local512'].ravel()
        anchor=np.load(root/'exp_00569/001_echo'/(tag+'.npz'))
        eq(p,r['Base'])
        eq(anchor['Long'],r['Long'])
        x=data[tag]
        v=reconstruct(x,32768,len(p))
        eq(r['counts'],v)
        labels=annotate(x,32768,len(p),pieces,bool(i))
        eq(r['labels'],labels)
        a,b,c,d=v.T
        freq=posterior(p,a/H,np.ones_like(b))
        prev=posterior(freq,c/np.maximum(1,b),b>0)
        near(r['Frequency'],freq)
        near(r['Previous'],prev)
        custom=(a+.01)/(H+100.)
        model=-np.log2(np.where(b==0,custom,(c+d*custom)/np.maximum(1,b+d)))
        near(model,r['Counts'])
        e=anchor['LongEvents']
        classes=np.digitize(e[:,0],[2,3,4,8])
        for k,ref in [('Broken',prev),('Phrases',prev),('CountsPlus',model)]:
            q=e[:,3 if k=='Broken' else 2].astype('f8')/np.maximum(1,e[:,1])
            near(posterior(ref,q,classes),r[k],2.e-6)
        advantage=(r['Phrases']-r['CountsPlus']).cumsum()
        pred=r['Phrases']-np.diff(np.logaddexp2(0,advantage),prepend=1.)
        near(pred,r['Blend'])
        assert r['Blend'].sum()-min(r['Phrases'].sum(),r['CountsPlus'].sum())<=1.00001
        rng=np.random.default_rng(5671+i)
        n=len(p)//512
        idx=rng.integers(n,size=(5000,n//64),dtype='i4')
        def moving(z):
            w=z.reshape(n,512).sum(1)
            return np.stack([np.roll(w,-j) for j in range(64)]).sum(0)[idx].sum(1)
        groups=info['scores'][tag]
        for j,name in enumerate(('All','Speaker','NoLetters','Whole','OtherLetters','Letters')):
            mask=np.ones_like(labels,bool) if not j else labels>2 if j==5 else labels==j
            if not mask.any():
                assert name not in groups
                continue
            group=groups[name]
            assert group['n']==mask.sum()
            for k,x in group['mean'].items():
                near(x,r[k][mask].mean())
            for k,x in group['total'].items():
                near(x,(r[k]-r['Phrases'])[mask].sum())
            if name in ('All','Whole'):
                units=moving(mask)
                for k,val in group['ci'].items():
                    y=(r[k]-r['Phrases'])*mask
                    near(val,[y.sum()/mask.sum(),*np.percentile(moving(y)/units,[2.5,97.5])])
                ci=[group['ci'][k] for k in ('Previous','Broken')]
                ok=all(a[0]>=(.05 if i else .001) for a in ci)
                sure=all(a[1]>0 for a in ci)
                assert group['decision']==('negative' if not ok else 'success' if sure else 'inconclusive')
        print('Verified counts, labels, cumulative prices and criteria',tag)


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:3]))
