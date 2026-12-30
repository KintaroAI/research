"""F350. Discover groups from word responses with fixed surrounding text."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from subword_common import observations,write
from subword_countwords import store
import subword_signatures as base
import word_hierarchy as probe

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00338-subword-grouping.json'
FILES=base.FILES+('subword_common','subword_grouping','word_hierarchy','test_subword_grouping','audit350')


def inputs(root):
    c,data=base.inputs(root)
    folder=root/'exp_00334/001_signatures'
    assert c==load(folder/'setup.json')
    r=load(folder/'verified.json')
    assert r==load(folder/'scores.json') and digest(folder/'setup.json')==r['setup']
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg=dict(f334=digest(folder/'verified.json'),code={k:digest(HERE/(k+'.py')) for k in FILES},
             spec_sha256=digest(SPEC),terms=list(base.prior.WORDS+base.filt.source.WORDS))
    assert len(set(cfg['terms']))==64
    p=base.paths(root)
    banks=[]
    for j in (330,313):
        with np.load(p[j]/'panel.npz') as z:
            names=z['word'].reshape(-1)+4*(np.arange(768)%8)
            ix=np.array([np.flatnonzero(names==x) for x in range(32)])
            assert ix.shape==(32,24)
            banks.append(ix)
    item={}
    for name,rows in data.items():
        item[name]={kind+'-'+k:y for kind,pair in zip(('Binary','Continuous'),rows[:2],strict=True)
                    for k,y in probe.prototypes(pair,banks).items()}
        for a in item[name].values():
            assert a.shape==(64,512) and len(np.unique(a,axis=0))>=32
    assert sum(map(len,item.values()))==24
    return cfg,item


def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    cfg,x=inputs(root)
    if mode=='preflight':
        probe.controls()
        cfg['observations']=observations(SPEC,{k:(0,v) for k,v in dict(source=4,markers=64,
                    replay=152064,uniqueness=24,linkage=4,gates=6).items()})
        return write(out/'setup.json',cfg)
    c=load(out/'setup.json')
    assert c.pop('observations') and c==cfg
    rng=np.random.default_rng(3501)
    order=rng.permutation(64)
    labels=np.tile(np.arange(32)//4,(5001,2))
    for bank in (labels[1:,:32],labels[1:,32:]):
        bank[:]=rng.permuted(bank,axis=1)
    raw,results={},{}
    for name,items in x.items():
        results[name]={}
        for tag,z in items.items():
            v,a=probe.view(z,order,labels)
            results[name][tag]=v
            label=name+'-'+tag
            raw[label]=store(out,label,a,mode=='verify')[0]
            print(label,round(v['purity'],4),round(v['hit'],4))
    s=dict(setup=digest(out/'setup.json'),raw=raw,views=results,**probe.decide(results))
    print(s['decision'],s['checks'])
    if mode=='verify':assert s==load(out/'scores.json')
    write(out/('verified.json' if mode=='verify' else 'scores.json'),s)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
