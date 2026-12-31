"""F583. Rebuild native serving indexes and price every F571 and F561 reference."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_paircost_data as data
import recsa_paircost_index as index
import recsa_paircost_time as bench
from recsa_streamrank import protected
from recsa_streamrank_data import frozen
from subword_common import write,load,digest,observations,fingerprint

eq = np.testing.assert_array_equal


def run(out,paths,lib,models,ranker,panel,df,pilot,verify):
    flags = models[1].letters.cpu().numpy()
    stores,anchors,builds,hashes,deviation = [],[],[],{},{}
    damaged = 0
    for b in (0,1):
        ref = data.references(paths,b)
        x = panel['bank'][b]
        store = index.Bank(lib,x,data.keys(paths,b),*data.indexes(paths,b),df,flags,b)
        assert store.build['profile']==load(paths[561]/'verified.json')['work']['index'][b]
        assert store.build['pair']==load(paths[578]/'verified.json')['space'][b]
        idx = ref['sample'] if pilot else slice(None)
        q,y = panel['query'][idx],panel['target'][idx]
        print('Ready bank',b,len(q),flush=True)
        raw,errors = {},{}
        for k in bench.ARMS:
            z,_ = bench.execute(models,ranker,store,q,y,k)
            errors[k] = data.compare(z,ref,k,idx)
            for key,item in z.items():
                if key in ('visited','features','v'):
                    item = np.frombuffer(bytes.fromhex(fingerprint(item)),dtype='u1')
                raw[k+'_'+key] = item
            del z
            print('Matched',k,b,errors[k],flush=True)
        for name in ('post','choice','cost','features','scores','ids'):
            eq(raw['Half_'+name],raw['Original_'+name])
        if pilot:
            broken = bench.alternate(raw['Half_top'],np.roll(raw['Half_literal'],len(q)//2,axis=0))
            changed = (broken!=raw['Half_ids']).any(1).sum()
            assert changed>0 and np.all(raw['Half_bill'][:,1]<=raw['Original_bill'][:,1])
            assert np.any(raw['Half_bill'][:,1]<raw['Original_bill'][:,1])
            damaged += int(changed)
        else:
            builds.append(store.build)
            stores.append(store)
            anchors.append(ref)
            hashes[str(b)] = protected(out/f'live{b}.npz',raw,verify)
            deviation[str(b)] = errors
    if pilot:
        return damaged
    path = out/'timings.json'
    if not verify:
        log = bench.measure(models,ranker,panel,stores,anchors)
        write(path,dict(**log,build=builds))
    log = load(path)
    for current,historical in zip(builds,log['build'],strict=True):
        for k in ('profile','storage','pair'):
            assert current[k]==historical[k]
    return dict(raw=hashes,deviation=deviation,timing=digest(path),**bench.summary(log))


@torch.no_grad()
def main(mode,out,root):
    assert mode in ('preflight','run','verify')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    cfg,paths,models,count,ranker,panel,df = data.setup(root)
    lib,cfg['compiler'] = index.compile_module()
    out.mkdir(exist_ok=True,parents=True)
    file = out/'setup.json'
    args = out,paths,lib,models,ranker,panel,df
    if mode=='preflight':
        import test_recsa_paircost
        test_recsa_paircost.tests()
        changed = run(*args,True,False)
        assert frozen(models,count,ranker[0])==cfg['frozen']
        cfg.update(rotated=changed,sample=data.samples().tolist())
        cfg['observations'] = observations(data.SPEC,dict(archives=(0,len(paths)),separate=(0,6144),
            anchors=(0,128),rotated=(0,changed),coverage=(0,4),decision=(0,6)))
        write(file,cfg)
        return
    approved = load(file)
    assert all(approved[k]==v for k,v in cfg.items()) and all(v['value']==0 for v in approved['observations'])
    verify = mode=='verify'
    result = run(*args,False,verify)
    assert frozen(models,count,ranker[0])==cfg['frozen']
    result['setup'] = digest(file)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('Practical and speed tests',result['decision'],result['speed'])


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
