"""Crossed per-history verification from raw pre-byte logits and F158 strings only."""
from pathlib import Path
import hashlib
import json
import math
import sys
import numpy as np

read=lambda file:json.loads(file.read_text())
sha=lambda file:hashlib.sha256(file.read_bytes()).hexdigest()
p,source=map(Path,sys.argv[1:])
rows=read(source/'setup.json')['rows'][256:384]
setup=read(p/'setup.json')
info=read(p/'verified.json')
assert info==read(p/'scores.json') and info['setup']==sha(p/'setup.json')
assert len(rows)==len(info['rows'])==128
for r,s in zip(rows,info['rows'],strict=True):
    assert all(r[k]==s[k] for k in r)
    assert s['cut']==((r['target']-128)//64)*64
    assert r['first']+4<=s['cut'] and 0<=s['other']<=s['cut']-4
    assert abs(r['first']-s['other'])>=4
print('arm, matched, swapped, strict old, strict recent, old positive, median old and recent bits, mean bytes')
effects={}
for name,r in info['results'].items():
    file=p/(name+'.npz')
    assert sha(file)==r['rows']
    arrays=np.load(file)
    z=arrays['logits'].astype(float)
    probs=np.empty((128,2,2,2))
    for i,row in enumerate(rows):
        for c,word in enumerate(row['pair']):
            part=z[i,:,:,c,:len(word),:]
            part=part-part.max(-1,keepdims=True)
            lp=(part-np.log(np.exp(part).sum(-1,keepdims=True)))/math.log(2)
            probs[i,:,:,c]=sum(lp[:,:,j,letter] for j,letter in enumerate(word.encode()))
    np.testing.assert_allclose(probs,arrays['scores'],rtol=0,atol=1e-7)
    old=np.empty(128)
    current=np.empty(128)
    matched=swapped=strict=recent=0
    for i,story in enumerate(probs):
        # Explicitly compare the cross cases held fixed at local A and local B.
        aa=story[0,0,0]-story[0,0,1]
        bb=story[1,1,1]-story[1,1,0]
        ab=story[0,1,0]-story[0,1,1]
        ba=story[1,0,1]-story[1,0,0]
        correct=min(aa,bb)>0
        matched+=correct
        swapped+=min(ab,ba)>0
        strict+=correct and min(ab,ba)>0
        recent+=correct and max(ab,ba)<0
        old[i]=((aa+ba)+(ab+bb))/4
        current[i]=(aa+bb)/2-old[i]
    assert (r['matched'],r['swapped'],r['strict'],r['recent_strict'])==(matched,swapped,strict,recent)
    for k,v in [('memory',old),('recent',current)]:
        np.testing.assert_allclose([v.mean(),np.median(v)],[r[k]['mean'],r[k]['median']],rtol=0,atol=1e-7)
        assert (v>0).sum()==r[k]['positive']
    effects[name]=old
    print(name,matched,swapped,strict,recent,(old>0).sum(),round(np.median(old),5),round(np.median(current),5),r['cost']['mean'])
    if name=='Raw':
        np.testing.assert_allclose(probs,setup['scores'],rtol=0,atol=1e-6)
draws=np.random.default_rng(200).integers(0,128,(5000,128))
for k,v in info['contrasts'].items():
    a,b=k.split('-')
    dif=effects[a]-effects[b]
    ci=np.quantile(dif[draws].mean(1),[.025,.975])
    np.testing.assert_allclose([dif.mean(),*ci],[v['gain'],*v['ci']],rtol=0,atol=1e-7)
    print(k,round(dif.mean(),5),np.round(ci,5))
print('audit passed',info['decision'],info['checks'])
