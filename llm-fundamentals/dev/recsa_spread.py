"""F566. Same tree and exact per-question posting budgets. Change the allocation."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_doublebank_data as data
import recsa_doublebank_search as original
import recsa_spread_search as search
import recsa_spread_read as read
import recsa_spread_stats as stats
from recsa_streamrank import protected,run as reader
from recsa_sharedprice import causal
from recsa_stream_read import future
from recsa_utility_data import archive
from subword_common import HERE,digest,load,write,observations

SPEC = HERE.parent/'tasks/00554-recsa-spread.json'
PIN = '4ab56068cb02760219a9052d80da72f9405784bd02403fe3e982da088f3e68e3'
MODULES = ('recsa_spread','recsa_spread_search','recsa_spread_read','recsa_spread_stats',
           'test_recsa_spread','audit566','audit566_search','audit566_stats')
eq = np.testing.assert_array_equal


def bind(root):
    cfg,paths,models,count,_,pilot,_,_,ranker = data.bind(root)
    p = paths[561] = root/'exp_00561/001_doublebank'
    assert digest(p/'verified.json')==digest(p/'scores.json')==PIN
    assert digest(p/'setup.json')==load(p/'verified.json')['setup']
    assert all(load(p/'setup.json')[k]==v for k,v in cfg.items())
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg['spec_sha256'] = digest(SPEC)
    cfg['archives']['561'] = PIN
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    return cfg,paths,models,count,pilot,ranker,data.join(paths)


def build(paths,models,j,x):
    lex = original.Index(x,models[1].letters.cpu().numpy(),j)
    assert lex.profile==load(paths[561]/'verified.json')['work']['index'][j]
    return lex


def preflight(root,cfg,paths,models,pilot,ranker,panel,base):
    from test_recsa_spread import tests
    tests()
    cfg['overlap'] = data.check_overlap(root,paths,panel)
    assert cfg['overlap']==load(paths[561]/'setup.json')['overlap']
    q,y,x = pilot[:,224:320],pilot[:,320:],pilot[:,:128]
    recent = future(models[0],q,y)
    good = float((recent-future(models[0],q,y,x)).mean())
    damaged = float((recent-future(models[0],q,y,np.roll(x,1,axis=0))).mean())
    assert len(q)==256 and good>=.02 and good>damaged
    cfg['control'] = [good,damaged]
    eq(base['queries'],read.reader.encode(models[1],panel['query']))
    price,cost = read.joint(models[0],panel['query'],panel['target'])
    eq(price,base['reference'])
    eq(cost,base['recent'])
    idx = np.r_[0:32,3072:3104]
    q,y = panel['query'][idx],panel['target'][idx]
    for j,text in enumerate(panel['bank']):
        archived = archive(paths[561],f'search{j}')
        lex = build(paths,models,j,text)
        small = lex.search(q)
        for field,v in small.items():
            eq(v,archived[field][idx])
        preview = search.lookup(lex,q)
        for k in search.MATCH:
            eq(preview[k+'_work'][:,2],small['Lex_work'][:,2])
        key = data.keys(paths,j)
        v = base['queries'][idx]
        proposals = {k:search.alternate(archived['Tree'][idx],small[z])
                     for k,z in [('Mix','Lex'),('Sample','Sample')]}
        selection = read.rank(models[1],ranker,text,q,key,v,proposals)
        for k in proposals:
            for field in ('ids','choice','values','features'):
                name=k+'_'+field
                eq(selection[name],archived[name][idx])
            ids = selection[k+'_choice']
            cosine = (read.unit(key[ids])*read.unit(v)[:,None]).sum(2)
            inputs = dict(query=q,target=y,records=text[ids],cosine=cosine)
            out = reader(models,'Shared',inputs)
            ref = archive(paths[561],f'read{j}',k+'_cost')[k+'_cost'][idx]
            np.testing.assert_allclose(out['cost'],ref,atol=2.e-11,rtol=0)
            causal(models,'Shared',out,*inputs.values())
            swapped = dict(inputs,cosine=cosine[:,::-1].copy(),records=text[ids[:,::-1]])
            np.testing.assert_allclose(reader(models,'Shared',swapped)['cost'],ref,atol=2.e-11,rtol=0)
        print('Qualified priority order, budgets and prior forecasts',j,flush=True)
        del lex,archived
    cfg['observations'] = observations(SPEC,dict(archives=(0,len(paths)),separate=(0,6144),
                  anchors=(0,len(idx)*2),pilots=(0,len(pilot)),coverage=(0,8),decision=(0,10)))


def compute(out,verify,paths,models,ranker,panel,base):
    q = panel['query']
    hashes,profiles,current,previous,marks,prices,selected = {},[],[],[],[],[],[]
    views = padded = 0
    for b,x in enumerate(panel['bank']):
        old = archive(paths[561],f'search{b}')
        prior = archive(paths[561],f'read{b}',*[k+'_cost' for k in search.BASE])
        index = build(paths,models,b,x)
        profiles.append(index.profile)
        print('Loaded bounded postings',b,flush=True)
        z = search.lookup(index,q)
        del index
        print('Allocated and scored lists',b,flush=True)
        key = data.keys(paths,b)
        choices = search.mix(z,old['Tree'])
        trace = read.rank(models[1],ranker,x,q,key,base['queries'],choices)
        scored,n,m = read.forecast(models,panel,x,key,trace,base)
        views += n
        padded += m
        hashes[f'search{b}'] = protected(out/f'search{b}.npz',dict(**z,**trace),verify)
        hashes[f'read{b}'] = protected(out/f'read{b}.npz',scored,verify)
        truth = panel['truth'][b]
        letters = models[1].letters.cpu().numpy()
        anchors = original.coverage(old,truth,x,letters)
        flags = search.flags(z,x,truth,letters)
        for k,alias in [('Mix','Lex'),('Sample','Sample')]:
            flags[k] = np.stack((anchors['Before'],anchors[alias]))
        marks.append(flags)
        current.append({k:v for k,v in z.items() if k.endswith(('_extra','_work')) or k=='offline'})
        previous.append({k:old[k] for k in ('Lex_work','Sample_work')})
        costs,records = {},{}
        for name in (*search.RUN,*search.BASE):
            r,c = (trace,scored) if name in search.RUN else (old,prior)
            costs[name] = c[name+'_cost']
            records[name] = (r[name+'_ids'],r[name+'_choice'])
        prices.append(costs)
        selected.append(records)
        print('Scored all predictions',b,n,m,flush=True)
        del old,trace,z,scored
    work = search.costs(current,previous,profiles,views,padded)
    costs = {k:np.stack([p[k] for p in prices]) for k in prices[0]}
    choices = {k:[np.stack([s[k][i] for s in selected]) for i in (0,1)] for k in selected[0]}
    access = {k:np.stack([s[k] for s in marks]) for k in marks[0]}
    results = stats.assess(panel['truth'],costs,base['recent'],choices,access,work)
    prev = load(paths[561]/'verified.json')['metrics']
    for k in search.BASE:
        for label in stats.SCOPES:
            assert prev[label]['table'][k]==results[label]['table'][k]
    print('Primary and full singles',results['decision'],results['singles'],flush=True)
    return dict(raw=hashes,work=work,metrics=results,decision=results['decision'])


@torch.no_grad()
def main(mode,out,root):
    assert mode in ('preflight','run','verify')
    cfg,paths,models,count,pilot,ranker,panel = bind(root)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    common = archive(paths[561],'common')
    if mode=='preflight':
        preflight(root,cfg,paths,models,pilot,ranker,panel,common)
        assert data.stream.frozen(models,count,ranker[0])==cfg['frozen']
        write(path,cfg)
        return
    setup = load(path)
    assert all(setup[k]==v for k,v in cfg.items()) and all(z['value']==0 for z in setup['observations'])
    verify = mode=='verify'
    result = compute(out,verify,paths,models,ranker,panel,common)
    assert data.stream.frozen(models,count,ranker[0])==cfg['frozen']
    result['setup'] = digest(path)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
