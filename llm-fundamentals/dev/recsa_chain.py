"""F538. Two searches with and without a chronological link. No fitting."""
from pathlib import Path
import sys
import time
import torch
import numpy as np
from subword_common import HERE,digest,load,write,observations
from recsa_mining import save
import recsa_chain_index as ix
from timefold_index import combine,unit
from lexbank_panel import arrange,release,material

SPEC=HERE.parent/'tasks/00526-recsa-chain.json'
MODULES=['recsa_chain','recsa_chain_index','test_recsa_chain','audit538','recsa_mining',
         'indexbatch_tree','timefold_index','lexbank_panel','twotrees_index','prekey_index',
         'scale_index','beam_index','subword_common']
PIN='26847af5d19edf8fa6c72db7d077449d8c099ab1d6b32da0a5e6e7d67f09e40d'
eq=np.testing.assert_array_equal


def inputs(data):
    source=data/'exp_00478/001_lexbank'
    assert digest(source/'verified.json')==digest(source/'scores.json')==PIN
    result=load(source/'verified.json')
    setup=load(source/'setup.json')
    assert digest(source/'setup.json')==result['setup']
    assert digest(source/'sources.npz')==setup['sources']
    assert digest(source/'rows.json')==setup['origins']
    for m,h in setup['code'].items():
        assert digest(HERE/(m+'.py'))==h
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg=dict(source=PIN,numpy=np.__version__,torch=torch.__version__,spec_sha256=digest(SPEC),
             code={m:digest(HERE/(m+'.py')) for m in MODULES})
    with np.load(source/'sources.npz') as f:
        raw=dict(f)
    for k,v in arrange(3072).items():
        eq(v,raw[k])
    assert raw['active'].shape==(3072,352) and raw['fill'].shape==(47616,128)
    matrices=[]
    known=[]
    for b in range(2):
        label=f'b{b}-keys'
        file=source/(label+'.npz')
        assert digest(file)==result['raw'][label]
        with np.load(file) as f:
            z=dict(f)
        eq(z['key'],combine(z['anchor'],z['earlier']))
        y=release(raw,b)
        ask=raw['ask'][b]
        known.append(y[np.argsort(ask)]>=0)
        bank=material(raw,b)
        eq(bank[y[y>=0]],raw['active'][ask[y>=0],:128])
        assert set(map(bytes,bank)).isdisjoint(map(bytes,raw['active'][ask[y<0],:128]))
        matrices.append((z,y,ask))
    eq(np.sum(known,0),np.ones(3072))
    eq(*(m['v'][np.argsort(a)] for m,y,a in matrices))
    return cfg,matrices


def pilot(keys,trees):
    for tag,t in trees.items():
        k=keys['A' if tag=='Alternate' else tag]
        q=unit(k[:2])
        fold=tag=='Fold'
        top,vis,_,_=ix.search(t,k,q,(16384,)*14,fold)
        eq(np.sort(vis,1),np.tile(np.arange(len(k)),(2,1)))
        direct=q@(k if fold else unit(k)).T
        eq(top,np.argsort(-direct,axis=1,kind='stable')[:,:8])
        if tag in ('A','B'):
            sample=np.random.default_rng(5382).choice(len(k),64,replace=False)
            wins=ix.search(t,k,unit(k[sample]),ix.WIDTH)[0][:,0]==sample
            print(tag,'self hits',wins.sum(),flush=True)
            assert wins.mean()>=.95


def main(mode,out,root):
    from test_recsa_chain import tests
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=True)
    setup=out/'setup.json'
    cfg,matrices=inputs(root)
    if mode=='preflight':
        tests()
        for b,(z,_,_) in enumerate(matrices):
            keys,trees,perm=ix.build(z,b)
            assert not np.array_equal(perm,np.arange(ix.N))
            pilot(keys,trees)
        cfg['observations']=observations(SPEC,dict(archives=(0,2),labels=(0,3072),
                          exact=(0,16),self=(0,256),planted=(0,4),decisions=(0,4)))
        write(setup,cfg)
        print('F478 alignment, exhaustive controls and self-search passed.')
        return
    metadata=load(setup)
    assert all(metadata[k]==v for k,v in cfg.items()) and all(g['value']==0 for g in metadata['observations'])
    results=[]
    raw={}
    for b,(z,y,ask) in enumerate(matrices):
        t=time.perf_counter()
        keys,trees,perm=ix.build(z,b)
        print(b,'indexes',time.perf_counter()-t,flush=True)
        for name,(layout,nodes) in trees.items():
            raw[f'{b}_{name}_layout']=layout
            raw[f'{b}_{name}_nodes']=nodes
        r=ix.content(keys['A'],keys['B'],trees['A'],trees['B'],trees['Alternate'],z['v'])
        print(b,'content',time.perf_counter()-t,flush=True)
        ix.links(r,keys,trees,perm,z['v'])
        r.update(source=y,ids=ask,perm=perm)
        results.append(r)
        print(b,'chronology',time.perf_counter()-t,flush=True)
    # Lock both ordinary searches before consulting known source addresses.
    for b,(z,y,ask) in enumerate(matrices):
        r=results[b]
        ta=raw[f'{b}_A_layout'],raw[f'{b}_A_nodes']
        ix.reference(r,dict(A=z['earlier'],B=z['anchor'][r['perm']]),dict(A=ta),r['perm'],z['v'],y)
        raw.update({str(b)+'_'+k:v for k,v in r.items()})
    stats=ix.report(results)
    verify=mode=='verify'
    stats.update(raw=save(out/'outputs.npz',raw,verify),setup=digest(setup))
    if verify:
        assert stats==load(out/'scores.json')
    for key,v in stats['results'].items():
        print(key,v,flush=True)
    write(out/('verified.json' if verify else 'scores.json'),stats)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
