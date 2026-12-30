"""F369. Recover chronology with a frozen dense reader using F359's shuffled inputs."""
from pathlib import Path
import math
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from subword_common import HERE,bind,digest,fingerprint,load,observations,vector,write
from subword_countwords import store
from subword_dense import Reader,text_scores,sample,WORDS
import chronology_probe as task

SPEC=HERE.parent/'tasks/00357-subword-chronology.json'
MODULES=['subword_dense','subword_chronology','chronology_probe','ordering_probe',
         'test_subword_chronology','audit369','audit359','subword_countwords']


def state(model):
    return fingerprint(vector(model).detach().cpu().numpy())


def inputs(data):
    corpus=data/'exp_00257/001_corpus'
    origin=data/'exp_00258/001_dense'
    prev=data/'exp_00359/001_ordering'
    gap=data/'exp_00348/001_gap'
    cfg=bind(corpus,SPEC,MODULES)
    for k,p in [(258,origin),(348,gap),(359,prev)]:
        score=load(p/'verified.json')
        assert score==load(p/'scores.json')
        train=score['training'] if k==258 else score
        assert digest(p/'setup.json')==train['setup']
        assert load(p/'setup.json')['f257']==cfg['f257']
        cfg['f'+str(k)]=digest(p/'verified.json')
    assert load(prev/'setup.json')['f348']==cfg['f348']
    check=load(origin/'verified.json')
    assert digest(origin/'terminal.pt')==check['training']['weights']
    assert digest(origin/'predictions.npz')==check['raw']
    model=Reader().eval().requires_grad_(False)
    model.load_state_dict(torch.load(origin/'terminal.pt',map_location='cpu',weights_only=True))
    model.cuda()
    cfg['weights']=state(model)
    assert digest(gap/'source.json')==load(gap/'setup.json')['source']
    assert digest(gap/'panel.npz')==load(gap/'source.json')['panels']['source']
    with np.load(gap/'panel.npz') as z:
        w=z['windows'][z['arrival'].ravel()]
    vocab=[bytes.fromhex(k) for k in load(corpus/'pieces.json')]
    panels={}
    for k,example in task.order.panels(w[512:],vocab):
        for name in (k,k+'-Split'):
            path=prev/(name+'.npz')
            assert digest(path)==score['raw'][name]
        with np.load(prev/(k+'.npz')) as z:
            for j,value in example.items():np.testing.assert_array_equal(z[j],value)
        with np.load(path) as z:
            record,split=task.order.score(z['StudentSplit'],example['perm'])
        assert record==score['results'][k]['Student']['views']['Split']
        panels[k]=(example,split)
    assert [len(a['ids']) for a,b in panels.values()]==[8192,8192,6291]
    counts=np.array(load(corpus/'verified.json')['splits']['train']['frequencies'])+1
    price=-np.log2(counts/counts.sum())
    return cfg,model,price,panels,w[:8,:64].reshape(8,4,16),corpus,origin


@torch.no_grad()
def cost(model,arr,prior):
    rows=arr[:,task.PATHS].reshape(-1,24,64)
    values=[]
    for i in range(0,len(rows),4):
        ids=torch.as_tensor(rows[i:i+4].reshape(-1,64).astype('i8'),device='cuda')
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
            score=model(ids,(slice(None),slice(0,63))).float()
        y=F.cross_entropy(score.flatten(0,1),ids[:,1:].reshape(-1),reduction='none')
        values.append(y.reshape(-1,24,63)/math.log(2))
    rest=torch.cat(values).cpu().numpy()
    first=prior[rows[:,:,:1]].astype('f4')
    return np.concatenate([first,rest],2)


def qualify(cfg,m,prior,pilot,corpus,origin):
    task.controls()
    c,p=text_scores(m,sample(corpus,'report',8))
    with np.load(origin/'predictions.npz') as z:
        agreed=float((p==z['predictions'][:8]).mean())
        change=float(np.abs(c-z['cost'][:8]).mean())
    print('F258',agreed,change,flush=True)
    assert p.size==8192 and agreed>=.999 and change<.01
    cfg['reference']=dict(agreement=agreed,difference=change)
    a=cost(m,pilot,prior)
    altered=pilot.copy()
    altered[:,3]=(altered[:,3]+1)%WORDS
    b=cost(m,altered,prior)
    for j,path in enumerate(task.PATHS):
        stop=np.flatnonzero(path==3)[0]*16
        np.testing.assert_array_equal(a[:,j,:stop],b[:,j,:stop])
        assert not np.array_equal(a[:,j,stop:],b[:,j,stop:])
    assert len(task.prices(a))==len(task.prices(b))==5
    assert state(m)==cfg['weights']
    values=dict(panels=3,model=p.size,paths=24,causal=len(pilot),methods=5,tests=7)
    cfg['observations']=observations(SPEC,{k:(0,int(v)) for k,v in values.items()})


def main(mode,out,data):
    torch.set_float32_matmul_precision('highest')
    out.mkdir(exist_ok=True,parents=True)
    cfg,m,prior,panels,*rest=inputs(data)
    setup=out/'setup.json'
    if mode=='preflight':
        qualify(cfg,m,prior,*rest)
        return write(setup,cfg)
    old=load(setup)
    assert old.pop('observations') and old.pop('reference') and old==cfg
    replay=mode=='verify'
    scores,raw={},{}
    for k,(ex,split) in panels.items():
        ids,perm=ex['ids'],ex['perm']
        z=cost(m,ids,prior)
        # No-context order has the same cost across all permutations.
        base=np.sort(prior[ids[:,task.PATHS]].reshape(len(ids),24,-1),axis=2).sum(2)
        u,_,_=task.pick(base,perm)
        assert u['rates']['tied']==1
        s,paths=task.analyze(z,perm,split)
        s['unigram']=u
        s['split']=int(split.sum())
        scores[k]=s
        raw[k]=store(out,k,dict(cost=z,**paths),replay)[0]
        print(k,{j:round(v['rates']['exact'],4) for j,v in s['methods'].items()},flush=True)
    assert state(m)==cfg['weights']
    floor=scores['Contiguous']['methods']['Full']['rates']['exact']
    record=dict(setup=digest(setup),panels=scores,raw=raw,
                decision=task.result(floor,scores['Gap']),sentence=task.result(floor,scores['Sentence']))
    if replay:assert record==load(out/'scores.json')
    write(out/('verified.json' if replay else 'scores.json'),record)
    print(record['decision'],record['sentence'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
