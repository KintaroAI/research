"""F491. Keep the shallow computation while teaching the same parent to compose twice."""
from pathlib import Path
import sys

import numpy as np
import torch

import edgelevel_score as old_score
import edgemix_fit as fit
import edgemix_io as io
import edgemix_score as score
import listener_adapter as bridge
import subword_edgelevel as prior
from envelope_io import numbers
from subword_common import HERE,bind,digest,fingerprint,load,observations,write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00479-subword-edgemix.json'
MODULES = prior.MODULES+['subword_edgemix','edgemix_fit','edgemix_io','edgemix_score',
                         'test_subword_edgemix','audit491']


def sources(root):
    parent = root/'exp_00487/001_edgelevel'
    s = load(parent/'verified.json')
    assert s==load(parent/'scores.json') and s['setup']==digest(parent/'setup.json')
    assert s['decision']==s['direct']==s['use']['Direct']=='success'
    args = prior.sources(parent,root)
    initial,models,writer,leaf,registry,cases,tags,pilot,train,archive = args
    assert all(load(parent/'setup.json')[k]==v for k,v in initial.items())
    corpus = root/'exp_00257/001_corpus'
    info = bind(corpus,SPEC,MODULES)
    letters = np.array([any(65<=n<=90 or 97<=n<=122 for n in bytes.fromhex(h))
                        for h in load(corpus/'pieces.json')])
    freq = np.array(load(corpus/'verified.json')['splits']['train']['frequencies'])
    info.update(f487=digest(parent/'verified.json'),initial=s['training']['Tree']['initial'],
                **{k:initial[k] for k in ('practice','models','leaf','writer','checkpoints')})
    for k,v in cases.items():
        tags[k]['earlier'] = score.earlier(v,letters,freq)
    return info,models,writer,leaf,registry,cases,tags,pilot,train,archive,parent,s


@torch.no_grad()
def replay(path,s,models,writer,source,cases,tags,pilot,archive):
    files,saved = {},{}
    old_tags = {k:{t:m for t,m in v.items() if t!='earlier'} for k,v in tags.items()}
    panels,controls,bank,y,frozen = prior.references(path,models,writer,source,cases,old_tags,
                                                  pilot,files,saved,True,archive)
    assert controls==load(path/'setup.json')['controls']
    actors = dict(Frozen=frozen)
    for layer in prior.fit.FITS:
        actor = prior.fit.fresh(layer,source)
        spec = s['training'][layer]
        weights = path/(layer+'.pt')
        assert spec['initial']==bridge.state(actor) and digest(weights)==spec['weights']
        actor.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
        actor.eval().requires_grad_(False)
        assert spec['final']==bridge.state(actor)
        actors[layer] = actor
    for k,panel in panels.items():
        for actor in actors.values():
            panel.evaluate(actor)
        assert old_score.assess(panel.cost,old_tags[k])==s['reports'][k]
        print(k,'F487 controls and forecasts replayed')
    assert files==s['files'] and saved==s['raw']
    return panels,actors,bank,y


def main(mode,out,root):
    torch.cuda.set_per_process_memory_fraction(.52)
    cfg,models,writer,leaf,registry,cases,tags,pilot,train,archive,path,s = sources(root)
    score.checks()
    source = registry['Soft28']
    setup = out/'setup.json'
    folder = out/'probe' if mode=='preflight' else out
    folder.mkdir(exist_ok=True)
    verify = mode=='verify'
    if mode!='preflight':
        initial = load(setup)
        assert all(initial[k]==v for k,v in cfg.items())
    reference,actors,bank,y = replay(path,s,models,writer,source,cases,tags,pilot,archive)
    files,saved,panels = {},{},{}
    cfg['controls'] = {}
    for k,ref in reference.items():
        panel = panels[k] = io.Panel(folder,k,ref.rows,ref.edges,ref.lm,files,saved,verify)
        panel.cost.update(ref.cost)
        io.raw_swap(panel)
        cfg['controls'][k] = score.qualify(panel.cost,tags[k]['earlier'])
        print(k,'three-leaf raw evidence',cfg['controls'][k])
    masks = fit.masks()
    store(folder,'schedule',masks,verify)
    cfg['masks'] = {k:fingerprint(v) for k,v in masks.items()}
    selection = {k:torch.as_tensor(v.reshape(-1),device='cuda') for k,v in masks.items()}
    x = prior.fit.cache(train,models,writer,source)
    cfg['features'] = fingerprint(x.cpu().numpy())
    assert cfg['features']==s['features']
    labels = numbers(train[:,192:])
    lm = models['B']
    prior.prior.frozen(cfg,models,writer,leaf,registry)
    if mode=='preflight':
        with torch.no_grad():
            test = io.Panel(folder,'pilot',pilot,bank,lm,files,saved,False)
            io.trio(test,'Tree',actors['Tree'])
        for name,label in fit.FITS:
            fit.disposable(name,label,lm,source,x,labels,selection[name])
            print('Isolated disposable update',name,label)
        prior.prior.frozen(cfg,models,writer,leaf,registry)
        n = sum(m['earlier'] for m in cfg['controls'].values())
        counts = dict(stories=24576,pilot=512,offsets=len(train),earlier=n,original=24576,
                      evidence=3,updates=len(fit.FITS),masks=4096,bytes=24576,causal=256,decisions=3)
        cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})
        print('All prerequisites passed')
        return write(setup,cfg)
    assert all(initial[k]==v for k,v in cfg.items())
    with torch.no_grad():
        for panel in panels.values():
            for name in ('Frozen','Short','Tree'):
                io.trio(panel,name,actors[name])
    fits = {}
    for name,label in fit.FITS:
        actor,rec = fit.fit(name,label,source,lm,x,labels,bank,y,out,selection[name],verify)
        fits[name+label] = rec
        assert rec['initial']==cfg['initial']
        io.arm(panels,name,actor)
        prior.prior.frozen(cfg,models,writer,leaf,registry)
        del actor
        print(name+label,'done. Peak memory in bytes',torch.cuda.max_memory_reserved())
    assert cfg['features']==fingerprint(x.cpu().numpy())
    reports = {k:score.assess(p.cost,tags[k]) for k,p in panels.items()}
    summary = score.combine(reports)
    result = dict(setup=digest(setup),files=files,raw=saved,training=fits,reports=reports,**summary)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print(summary)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
