"""F535. Test whether the exact nearby permission helps outside edited cases."""
from pathlib import Path
import sys
import numpy as np
import torch

import audit535_source as audit
import audit535 as cpu
import recsa_natural_source as source
import recsa_natural_reads as reads
import recsa_natural_policy as policy
from recsa_decoy_metrics import permission
from recsa_mining import save
from subword_common import HERE,load,digest,write,observations,stream

SPEC = HERE.parent/'tasks/00523-recsa-naturalguard.json'
MODS = ['recsa_naturalguard','recsa_natural_reads','recsa_natural_source','recsa_natural_policy',
        'test_recsa_naturalguard','audit535','audit535_source','audit519_search',
        'suffix_panel','story_corpus','subword_recheck','recheck_archive','recsa_mining']
PATHS = {257:'corpus',435:'length',441:'locate',459:'ordinary',516:'transferage',521:'trigger',
         525:'call',530:'decoy'}
PINS = {
    257:'3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b',
    435:'5f8b7ead2bd47a62d7db5a5980822a02bac7dd9fd2244f2af686d21ee2a6265c',
    441:'89ab7cd03524cc1a06340179ea746c1c794cf0bfd09364606a2eb2442d4ccd31',
    459:'68dd6b311ac42eb3bf9245d569cfd677119cb6678ccec8f67c71db065549072b',
    516:'0eab34d2475ce80d8663497fc1c8a9b432238866c9e01aff6ed2278e13287d3d',
    521:'e1efe1e4c066bfda16a1a6dcab56a9080e106ae69a55577bff8040d54e9bea9c',
    525:'745f4fee1d57d6d17ba52b28d7a45197822acd4a441ff9bd33868adef663ebc4',
    530:'6d6cfe300c3218276bb8912da119e5ccf57f8ae060063e34e78dd26515b3806c',
}
eq = np.testing.assert_array_equal


def setup(out,root,cache):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    paths = {i:root/f'exp_{i:05d}/001_{name}' for i,name in PATHS.items()}
    hashes = {k:digest(HERE/(k+'.py')) for k in MODS}
    prev = {}
    for i,p in paths.items():
        assert digest(p/'verified.json')==digest(p/'scores.json')==PINS[i]
        r = load(p/'verified.json')
        assert r['setup']==digest(p/'setup.json')
        if i not in (257,435):
            assert r['raw']==digest(p/'outputs.npz')
        prev[i] = load(p/'setup.json')
        for k,v in prev[i]['code'].items():
            assert digest(HERE/(k+'.py'))==v
            hashes[k] = v
    for i,name,result in [(435,'DenseLong-16384.pt','DenseLong'),(441,'lookup-8192.pt','training')]:
        r = load(paths[i]/'verified.json')
        key = 'states' if i==435 else 'weights'
        assert digest(paths[i]/name)==r[result][key][-1]
    assert digest(paths[435]/'DenseLong-16384.pt')==prev[521]['checkpoint']
    assert digest(paths[441]/'pairs.npz')==prev[441]['pairs']
    assert digest(paths[257]/'report.bin')==load(paths[257]/'verified.json')['splits']['report']['sha']
    r = load(paths[525]/'verified.json')
    assert r['fit']['caller-4096.pt']==digest(paths[525]/'caller-4096.pt')
    with np.load(paths[525]/'outputs.npz') as data:
        assert np.quantile(data['cal_learned'],.87)==r['learned']==prev[530]['threshold']==policy.CUT
    d = load(paths[530]/'verified.json')
    assert d['decision']=='success' and d['retention'][-2:]==[[78,82],[30,31]]
    assert torch.cuda.get_device_name()==prev[525]['device']==prev[521]['device']
    assert torch.cuda.get_device_name(1)==prev[530]['locator_device']==prev[459]['device']
    cfg = load(out/'source.json')
    info = source.refs(root,cache)[0]
    assert all(cfg[k]==v for k,v in info.items()) and cfg['windows']==digest(out/'windows.npz')
    with np.load(out/'windows.npz') as data:
        x = data['ids']
        assert x.shape==(512,16385) and x.max()<10000
        assert cfg['matches']=={k:int(data[k].sum()) for k in ('caller','continuation')}
    with np.load(paths[441]/'pairs.npz') as fields:
        lex = {k:fields[k] for k in ('complete','labels')}
        assert (lex['labels']>0).sum()==404
    meta = dict(code=hashes,spec_sha256=digest(SPEC),files={str(i):sha for i,sha in PINS.items()},
                device=torch.cuda.get_device_name(),locator_device=torch.cuda.get_device_name(1),
                torch=str(torch.__version__),numpy=np.__version__,source=digest(out/'source.json'),
                documents=cfg['documents'],matches=cfg['matches'],threshold=policy.CUT)
    return meta,paths,x,lex


def control(paths,models,lex,root):
    old = stream(paths[257],'report')[:120*16385].reshape(120,16385)
    signal = models.predict(old)
    with np.load(paths[525]/'outputs.npz') as raw:
        prior = {k:raw[k] for k in ('target','ordinary_learned','ordinary_log','ordinary_first',
                                   'absent','flag','work')}
    eq(prior['ordinary_learned'],signal)
    eq(prior['target'],old[:,-128:])
    eq(prior['flag'],lex['labels']>0)
    ref = load(paths[525]/'verified.json')['policies']['Learned']['ordinary']
    call = signal>policy.CUT
    assert call.sum()==ref['calls']==2170 and prior['work'][call].sum()==ref['work']==260700
    names = prior['flag'][prior['target']]
    assert names.sum()==588 and prior['absent'].sum()==90
    diff = call*(prior['ordinary_log'][:,:,0]-prior['ordinary_log'][:,:,1])
    for tag,mask in [('overall',np.ones_like(names)),('names',names),('absent',prior['absent'])]:
        assert abs(diff[mask].mean()-ref[tag][0])<1e-12
    with np.load(paths[521]/'outputs.npz') as ref, np.load(paths[459]/'outputs.npz') as archive:
        z = ref['ordinary'][:2].copy()
        for i in range(2):
            r,logits = reads.one(models,old[i],lex,True)
            lo,hi = archive['offsets'][i:i+2]
            for k in ('keys','slots'):
                eq(r[k],archive[k][lo:hi])
            for k in ('remote','queries'):
                eq(r[k],archive[k][i])
            for k in ('pos','work','absent'):
                eq(r[k],ref[k][i])
            eq(logits,z[i])
            batch = {k:v if k in ('slots','keys') else v[None] for k,v in r.items()}
            batch['offsets'] = np.array([0,len(r['slots'])])
            cpu.search(batch,root,old[i:i+1])
            eq(r['first'],prior['ordinary_first'][i])
            np.testing.assert_allclose(r['log'],prior['ordinary_log'][i],atol=1e-12,rtol=0)
    eq(permission(np.array([1.,1.,1.,1.]),np.array([1.,1.-1.e-6,.99]),[0,1,2,3,3]),
       [False,False,True,True])
    return int(signal.size)


def qualify(out,root,cache,meta,paths,x,lex,models):
    old = control(paths,models,lex,root)
    print('Recovered earlier forecasts, addresses and costs',old,flush=True)
    for i in (0,256):
        reads.changed_suffix(models,x[i],lex)
    counts = []
    for seq in x:
        pools = reads.pools(seq,lex)
        labels = reads.labels(seq,lex,pools)
        counts.append([labels[k].sum() for k in ('name','absent','distant')])
    meta['counts'] = np.sum(counts,axis=0).tolist()
    names,absent,distant = meta['counts']
    print('Names, absent, distant',names,absent,distant,flush=True)
    assert names>=1600 and absent>=200 and distant>0
    models.frozen()
    audit.windows(out,root,cache)
    meta['observations'] = observations(SPEC,dict(archives=(0,8),windows=(0,512),names=(0,names),
        absent=(0,absent),old=(0,old),forecast=(0,256),causality=(0,2),
        random=(0,policy.examples()),decision=(0,4)))
    write(out/'setup.json',meta)


def main(mode,out,root,cache):
    assert mode in ('preflight','run','verify') and torch.cuda.device_count()==2
    if mode=='preflight' and not (out/'source.json').exists():
        source.windows(out,root,cache)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.36)
    torch.cuda.set_per_process_memory_fraction(.12,device=1)
    cfg,paths,x,lex = setup(out,root,cache)
    models = reads.Models(paths)
    if mode=='preflight':
        qualify(out,root,cache,cfg,paths,x,lex,models)
        return
    ok = load(out/'setup.json')
    assert all(ok[k]==v for k,v in cfg.items()) and all(o['value']==0 for o in ok['observations'])
    verify = mode=='verify'
    data = reads.collect(models,x,lex,out,verify)
    assert [data[k].sum() for k in ('name','absent','distant')]==ok['counts']
    models.frozen()
    assert all(np.isfinite(v).all() for v in data.values())
    result = policy.score(data)
    result.update(setup=digest(out/'setup.json'),logits=digest(out/'logits.npy'),
                  raw=save(out/'outputs.npz',data,verify))
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('Primary',result['decision'],'assignment',result['assignment'],flush=True)


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
