"""F507. Compare the original merge with a parent informed of both child sizes."""
from pathlib import Path
import sys

import numpy as np
import torch

import audit507
import edgecount_fit as fit
import edgecount_io as io
import edgecount_score as score
import edgemix_score
import listener_adapter as bridge
import subword_edgemix as old
import subword_edgepack
import subword_edgepractice as prior501
from envelope_io import numbers
from subword_common import HERE,bind,digest,fingerprint,load,observations,write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00495-subword-edgecount.json'
MODULES = prior501.MODULES+['subword_edgecount','edgecount_fit','edgecount_io','edgecount_score',
                            'test_subword_edgecount','audit507']


def sources(root):
    path = root/'exp_00501/001_edgepractice'
    s,c = prior501.archive(path)
    assert s['decision']=='negative' and all(v['old']['retained']=='success' for v in s['schedules'].values())
    info,models,writer,leaf,registry,cases,tags,masks,pilot,train,quarter,ref = prior501.sources(root)
    assert all(c[k]==v for k,v in info.items())
    cfg = bind(root/'exp_00257/001_corpus',SPEC,MODULES)
    cfg.update({k:v for k,v in info.items() if k not in cfg})
    cfg['f501'] = digest(path/'verified.json')
    cfg['start'] = bridge.state(fit.fresh('Tree',registry['Soft28']))
    return cfg,models,writer,leaf,registry,cases,tags,masks,pilot,train,quarter,ref


def main(mode,out,root):
    torch.cuda.set_per_process_memory_fraction(.52)
    cfg,models,writer,leaf,registry,cases,tags,masks,pilot,train,quarter,ref = sources(root)
    archive,prior,s,f497,setup497,setup491 = ref
    source,lm = registry['Soft28'],models['B']
    score.checks()
    setup = out/'setup.json'
    folder = out/'probe' if mode=='preflight' else out
    folder.mkdir(exist_ok=True)
    verify = mode=='verify'
    if mode!='preflight':
        initial = load(setup)
        assert all(initial[k]==v for k,v in cfg.items())
    originals = {k:cases[k] for k in tags}
    previous,actors,bank,y = old.replay(prior,s,models,writer,source,originals,tags,pilot,archive)
    controls = dict(Short=actors['Short'],QuarterTree=quarter)
    panels,files,saved = {},{},{}
    cfg['controls'] = {}
    for k,rows in cases.items():
        edges = previous[k].edges if k in previous else None
        test = panels[k] = io.references(folder,k,rows,edges,models,writer,source,files,saved,
                                         verify,controls,f497)
        if k in previous:
            for label in ('FrozenShort','Direct','Tree'):
                test.cost[label] = previous[k].cost[label]
        cfg['controls'][k] = edgemix_score.qualify(test.cost,masks[k]['earlier'])
        print(k,'original costs, wires and evidence replayed',cfg['controls'][k])
    assert cfg['controls']==setup497['controls']
    baseline = audit507.archive(root,cases,mode=="preflight")
    print("Archived F501 positions and costs checked")
    plan = fit.schedule(setup491['masks'])
    store(folder,'schedule',dict(depth=plan),verify)
    depths = torch.as_tensor(plan.reshape(-1),device='cuda')
    x = fit.prior.cache(train,models,writer,source)
    cfg['features'] = fingerprint(x.cpu().numpy())
    assert cfg['features']==s['features']==setup491['features']
    targets = numbers(train[:,192:])

    def frozen():
        subword_edgepack.frozen(cfg,models,writer,leaf,registry)
        assert bridge.state(quarter)==cfg['quarter']

    frozen()
    if mode=='preflight':
        for name,label in fit.FITS:
            fit.disposable(name,label,lm,source,x,targets,depths)
            print('Isolated practice and inactive gradients verified',name,label)
        frozen()
        count = sum(v['earlier'] for v in cfg['counts'].values())
        counts = dict(stories=32768,pilot=len(pilot),offsets=len(train),earlier=count,original=32768,
                      evidence=4,updates=len(fit.FITS),masks=len(plan),bytes=24576,causal=256,decisions=3)
        cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})
        print('All prerequisites passed')
        return write(setup,cfg)
    assert all(initial[k]==v for k,v in cfg.items())
    training,layers,log = {},{},{}
    for name,label in fit.FITS:
        actor,record = fit.fit(name,label,source,lm,x,targets,bank,y,out,depths,verify)
        assert record['initial']==cfg['start']
        training[name+label] = record
        layers[name,label] = actor
        frozen()
        print(name+label,'complete. Peak GPU bytes',torch.cuda.max_memory_reserved())
    assert cfg['features']==fingerprint(x.cpu().numpy())
    for (name,label),layer in layers.items():
        io.arm(panels,name,layer,log)
        assert bridge.state(layer)==training[name+label]['final']
        print(name+label,'terminal forecasts complete')
    frozen()
    reports = {k:score.assess(p.cost,masks[k],tags.get(k),baseline[k]) for k,p in panels.items()}
    summary = score.combine(reports)
    result = dict(routing=log,setup=digest(setup),reports=reports,training=training,files=files,raw=saved,**summary)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print(summary)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
