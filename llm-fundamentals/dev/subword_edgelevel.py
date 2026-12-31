"""F487. Reuse the same Q4 operator at two levels with fixed original leaves."""
from pathlib import Path
import sys

import numpy as np
import torch

import edgelevel_fit as fit
import edgelevel_io as io
import edgelevel_score as score
import subword_edgepack as prior
from envelope_io import numbers
from subword_common import HERE,bind,digest,fingerprint,load,observations,stream,write

SPEC = HERE.parent/'tasks/00475-subword-edgelevel.json'
MODULES = prior.MODULES+['subword_edgelevel','edgelevel_panel','edgelevel_fit','edgelevel_io',
                         'edgelevel_score','test_subword_edgelevel','audit487']


def sources(out,root):
    parent = root/'exp_00484/001_edgepack'
    s = load(parent/'verified.json')
    assert s==load(parent/'scores.json') and s['setup']==digest(parent/'setup.json')
    assert s['decision']=='success' and s['shortest']==4
    prev,models,writer,leaf,registry,cases,tags,_,_ = prior.inputs(parent,root)
    assert all(load(parent/'setup.json')[k]==v for k,v in prev.items())
    corpus = root/'exp_00257/001_corpus'
    info = bind(corpus,SPEC,MODULES)
    src = load(out/'source.json')
    assert digest(out/'selection.npz')==src['sha']
    with np.load(out/'selection.npz') as z:
        offsets = z['starts']
    assert offsets.min()>=212000000 and len(np.unique(offsets))==len(offsets)==fit.STEPS*fit.BATCH
    train = np.lib.stride_tricks.sliding_window_view(stream(corpus,'train'),214)[offsets]
    with np.load(root/'exp_00469/001_bitmerge/selection.npz') as z:
        pilot = z['pilot']
    letters = np.array([any(65<=n<=90 or 97<=n<=122 for n in bytes.fromhex(h))
                        for h in load(corpus/'pieces.json')])
    freq = np.array(load(corpus/'verified.json')['splits']['train']['frequencies'])
    groups = {k:score.groups(v,letters,freq) for k,v in cases.items()}
    info.update(f484=digest(parent/'verified.json'),source=digest(out/'source.json'),
                practice=fingerprint(train),
                **{k:prev[k] for k in ('models','leaf','writer','checkpoints')})
    return info,models,writer,leaf,registry,cases,groups,pilot,train,(parent,s)


@torch.no_grad()
def references(folder,models,writer,source,cases,tags,pilot,files,saved,verify,archive):
    frozen = fit.fresh('Frozen',source)
    panels,controls = {},{}
    for name,rows in cases.items():
        edges = io.leaves(folder,name,rows,models,writer,source,verify,files)
        panel = panels[name] = io.Panel(folder,name,rows,edges,models['B'],files,saved,verify)
        panel.replay(frozen,*archive)
        panel.originals()
        controls[name] = score.qualify(panel.cost,tags[name])
        print(name,'raw evidence and Q4 replay passed',controls[name])
    bank = io.leaves(folder,'pilot',pilot,models,writer,source,verify,files)
    return panels,controls,bank,numbers(pilot[:,192:]),frozen


def main(mode,out,root):
    torch.cuda.set_per_process_memory_fraction(.52)
    cfg,models,writer,leaf,registry,cases,tags,pilot,train,archive = sources(out,root)
    source = registry['Soft28']
    score.checks()
    setup = out/'setup.json'
    if mode!='preflight':
        initial = load(setup)
        assert all(initial[k]==v for k,v in cfg.items())
    folder = out/'probe' if mode=='preflight' else out
    folder.mkdir(exist_ok=True)
    verify = mode=='verify'
    files,saved,training = {},{},{}
    panels,controls,bank,targets,frozen = references(folder,models,writer,source,cases,tags,
                                                    pilot,files,saved,verify,archive)
    cfg['controls'] = controls
    lm = models['B']
    if mode=='preflight':
        with torch.no_grad():
            probe = io.Panel(folder,'pilot',pilot,bank,lm,files,saved,False)
            probe.evaluate(frozen)
            for tag in ('PairSwap','FirstSwap','Reverse'):
                assert torch.equal(io.change(io.change(bank,tag),tag),bank)
        for name in fit.FITS:
            fit.check_update(name,source,lm,bank,targets)
            print('Isolated update and gradient check passed for',name)
        prior.frozen(cfg,models,writer,leaf,registry)
        counts = dict(stories=24576,pilot=512,offsets=len(train),updates=len(fit.FITS),
                      old=sum(v['old'] for v in controls.values()),earliest=sum(v['first'] for v in controls.values()),
                      replay=24576,evidence=3,bytes=24576,causal=256,decisions=3)
        cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})
        print('All prerequisites passed')
        return write(setup,cfg)
    assert initial['controls']==controls
    with torch.no_grad():
        for panel in panels.values():
            panel.evaluate(frozen)
    x = fit.cache(train,models,writer,source)
    y = numbers(train[:,192:])
    stamp = fingerprint(x.cpu().numpy())
    for name in fit.FITS:
        actor,training[name] = fit.fit(name,source,lm,x,y,bank,targets,out,verify)
        with torch.no_grad():
            for panel in panels.values():
                panel.evaluate(actor)
        prior.frozen(cfg,models,writer,leaf,registry)
        del actor
        print(name,'complete. Maximum reserved bytes',torch.cuda.max_memory_reserved())
    assert stamp==fingerprint(x.cpu().numpy())
    for direct in (True,False):
        assert len({v['initial'] for k,v in training.items() if k.startswith('Direct')==direct})==1
    reports = {k:score.assess(p.cost,tags[k]) for k,p in panels.items()}
    combined = score.combine(reports)
    result = dict(setup=digest(setup),files=files,raw=saved,reports=reports,
                  training=training,features=stamp,**combined)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print(combined)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
