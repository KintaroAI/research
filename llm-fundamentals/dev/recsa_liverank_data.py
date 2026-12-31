"""F557. Bind the native candidate lists and two frozen forecast archives."""
import numpy as np
import torch

from recsa_utility_data import archive
import recsa_fastpost_data as old
from recsa_interaction_model import fresh
from subword_common import HERE,load,digest,fingerprint,vector

SPEC = HERE.parent/'tasks/00545-recsa-liverank.json'
MODULES = ('recsa_liverank_data','recsa_liverank','recsa_liverank_timing',
           'recsa_liverank_select','test_recsa_liverank','audit557')
PINS = {550:'7786de409add230197420b194b5ac149422e34041fa554d4db656ca7cf4aaf11',
        551:'8dd9185e9e7af14c28a7302ae9c41742acd637fc52a6c6321a91f83b39fdefef',
        553:'1247efcf1020a3d78f32d3e600a429782d4892823f73571a2123b45def4fcdf9'}
READERS = ('Shared','Pointer')
CHOICES = ('Original','Exact','Found')
eq = np.testing.assert_array_equal


def bind(root):
    cfg,paths = old.bind(root)
    for n,suffix in [(545,'interaction'),(548,'admitted'),(550,'fastpost'),(551,'finalists'),(553,'streamrank')]:
        p = paths[n] = root/f'exp_{n:05d}/001_{suffix}'
        r,s = load(p/'verified.json'),load(p/'setup.json')
        h = digest(p/'verified.json')
        if n in PINS:
            assert h==PINS[n]
        assert r==load(p/'scores.json') and s['device']=='NVIDIA GeForce RTX 4090'
        assert r['setup']==digest(p/'setup.json')
        for k,v in s['code'].items():
            assert digest(HERE/(k+'.py'))==v
            cfg['code'][k]=v
        cfg['archives'][str(n)] = h
        if n in (545,548):
            assert digest(p/'outputs.npz')==r['raw']
        elif n==550:
            assert cfg['cpp']==s['cpp'] and r['decision']=='success'
        elif n==551:
            assert digest(p/'outcomes.npz')==r['raw']
        else:
            for prev in (545,548,549):
                assert cfg['archives'][str(prev)]==s['archives'][str(prev)]
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    cfg['spec_sha256']=digest(SPEC)
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    prior=load(paths[548]/'verified.json')
    assert digest(paths[548]/'fit.npz')==prior['fit']
    best=prior['training']['FoundCombine']
    assert best['best']==3072
    path=paths[548]/'FoundCombine-3072.pt'
    assert digest(path)==best['hashes']['3072']==s['checkpoint']
    cfg['checkpoint']=digest(path)
    return cfg,paths


def weights(paths):
    state=torch.load(paths[548]/'FoundCombine-3072.pt',map_location='cpu',weights_only=True)
    assert sum(v.numel() for v in state.values())==705
    with np.load(paths[548]/'fit.npz') as f:
        return state,f['Found_mean'],f['Found_sd']


def anchors(paths,name,b):
    sl=slice(b*3072,(b+1)*3072)
    costs={}
    if name=='478':
        prefix=f'Rare_{b}_'
        with np.load(paths[545]/'outputs.npz') as x, np.load(paths[548]/'outputs.npz') as y:
            ids=x[prefix+'ids']
            feat=x[prefix+'x']
            score=y[prefix+'FoundCombine_scores']
        with np.load(paths[551]/'outcomes.npz') as old:
            pairs={k:old['Rare_'+k+'_ids'][sl] for k in CHOICES}
            for k in CHOICES:
                for r in READERS:
                    costs[k+'-'+r]=old['Rare_'+k+'_'+r][sl]
    else:
        prefix=f'RareKeys_{b}_'
        x=archive(paths[553],'selection',*(prefix+k for k in ('ids','features','score',*CHOICES)))
        ids,feat,score=(x[prefix+k] for k in ('ids','features','score'))
        pairs={k:x[prefix+k] for k in CHOICES}
        y=archive(paths[553],'RareKeys',*(k+'_'+r+'_cost' for k in ('Exact','Found') for r in READERS))
        for k in ('Exact','Found'):
            for r in READERS:
                costs[k+'-'+r]=y[k+'_'+r+'_cost'][sl]
    return dict(ids=ids,features=feat,scores=score,pairs=pairs,cost=costs)


def panel(paths,name):
    rows=old.panel(paths,name)
    for b,a in enumerate(rows):
        ref=anchors(paths,name,b)
        ref['lexical']=archive(paths[550],name+str(b))
        eq(ref['ids'],ref['lexical']['pool'][:,:16])
        eq(ref['pairs']['Original'],a['final'])
        for r in READERS:
            anchor=ref['cost'].setdefault('Original-'+r,a['ref'][r])
            np.testing.assert_allclose(anchor,a['ref'][r],atol=2.e-11,rtol=0)
        ref['cost']['Recent']=a['ref']['Recent']
        a['anchor']=ref
    return rows


def frozen(models,ranker):
    return old.prior.old.frozen(models)+[fingerprint(vector(ranker[0]).numpy())]


def setup(root):
    cfg,paths=bind(root)
    info,_,models,_=old.prior.old.setup(root)
    torch.cuda.set_per_process_memory_fraction(.28)
    state,mean,sigma=weights(paths)
    net=fresh('Combine')
    net.load_state_dict(state)
    ranker=(net.cpu().double().eval().requires_grad_(False),mean,sigma)
    cfg.update({k:info[k] for k in ('torch','numpy','device')})
    cfg.update(frozen=frozen(models,ranker))
    assert cfg['device']=='NVIDIA GeForce RTX 4090'
    return cfg,models,ranker,{name:panel(paths,name) for name in old.PANELS}
