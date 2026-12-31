"""F501. Practice just one temporal grouping, then test both on frozen weights."""
from pathlib import Path
import sys

import numpy as np
import torch

import edgefill_score as original
import edgepractice_fit as fit
import edgepractice_io as io
import edgepractice_score as score
import edgemix_score
import listener_adapter as bridge
import subword_edgefill as before
import subword_edgemix as old
import subword_edgepack
from envelope_io import numbers
from subword_common import HERE,bind,digest,fingerprint,load,observations,write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00489-subword-edgepractice.json'
MODULES = before.MODULES+['subword_edgepractice','edgepractice_fit','edgepractice_io',
                          'edgepractice_score','test_subword_edgepractice','audit501']


def archive(folder):
    s = load(folder/'verified.json')
    assert s==load(folder/'scores.json') and s['setup']==digest(folder/'setup.json')
    return s,load(folder/'setup.json')


def sources(root):
    previous = root/'exp_00497/001_edgefill'
    mixed = root/'exp_00491/001_edgemix'
    f497,s497 = archive(previous)
    f491,s491 = archive(mixed)
    assert s497['f491']==digest(mixed/'verified.json')
    assert f491['decision']=='success' and f497['decision']=='negative'
    info,models,writer,leaf,registry,cases,tags,pilot,train,parent,prior,study = old.sources(root)
    assert all(s491[k]==v for k,v in info.items())
    assert digest(previous/'source.json')==s497['source']
    assert load(previous/'source.json')['packet']==digest(previous/'selection.npz')
    with np.load(previous/'selection.npz') as z:
        cases['fresh'] = z['fresh']
    corpus = root/'exp_00257/001_corpus'
    freq = np.asarray(load(corpus/'verified.json')['splits']['train']['frequencies'])
    pieces = [bytes.fromhex(v) for v in load(corpus/'pieces.json')]
    letters = np.array([any(65<=v<=90 or 97<=v<=122 for v in piece) for piece in pieces])
    masks = {k:original.groups(x,letters,freq) for k,x in cases.items()}
    counts = {k:original.qualify(v) for k,v in masks.items()}
    assert counts==s497['counts']
    quarter = fit.prior.fresh('Tree',registry['Soft28'])
    weights = mixed/'QuarterTree.pt'
    record = f491['training']['QuarterTree']
    assert record['weights']==digest(weights) and bridge.state(quarter)==record['initial']
    quarter.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    quarter.eval().requires_grad_(False)
    assert bridge.state(quarter)==record['final']
    cfg = bind(corpus,SPEC,MODULES)
    cfg.update(f497=digest(previous/'verified.json'),f491=digest(mixed/'verified.json'),
               quarter=record['final'],counts=counts,schedule=fingerprint(fit.schedule(s491['masks'])),
               **{k:info[k] for k in ('f487','initial','practice','writer','models','leaf','checkpoints')})
    ref = (parent,prior,study,f497,s497,s491)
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
    training,layers = {},{}
    for name,label in fit.FITS:
        actor,record = fit.fit(name,label,source,lm,x,targets,bank,y,out,depths,verify)
        assert record['initial']==cfg['initial']
        training[name+label] = record
        layers[name,label] = actor
        frozen()
        print(name+label,'complete. Peak GPU bytes',torch.cuda.max_memory_reserved())
    assert cfg['features']==fingerprint(x.cpu().numpy())
    for (name,label),layer in layers.items():
        io.arm(panels,name,layer)
        assert bridge.state(layer)==training[name+label]['final']
        print(name+label,'terminal forecasts complete')
    frozen()
    reports = {k:score.assess(p.cost,masks[k],tags.get(k)) for k,p in panels.items()}
    summary = score.combine(reports)
    result = dict(setup=digest(setup),reports=reports,training=training,files=files,raw=saved,**summary)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print(summary)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
