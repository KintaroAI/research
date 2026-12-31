"""F497. Test balanced completion on frozen three-leaf forecasts."""
from pathlib import Path
import sys

import numpy as np
import torch

import edgefill_io as io
import edgefill_score as score
import edgemix_score
import listener_adapter as bridge
import subword_edgepack
import subword_edgemix as prior
from edgefill_panel import SOURCE
from edgelevel_fit import fresh
from subword_common import HERE,bind,digest,load,observations,write

SPEC = HERE.parent/'tasks/00485-subword-edgefill.json'
MODULES = prior.MODULES+['subword_edgefill','edgefill_panel','edgefill_io','edgefill_score',
                         'test_subword_edgefill','audit497']


def sources(out,root):
    parent = root/'exp_00491/001_edgemix'
    s = load(parent/'verified.json')
    assert s==load(parent/'scores.json') and s['setup']==digest(parent/'setup.json')
    assert s['decision']=='success' and set(s['transfer'].values())=={'negative'}
    info,models,writer,leaf,registry,cases,_,pilot,_,_,old,ref = prior.sources(root)
    assert all(load(parent/'setup.json')[k]==v for k,v in info.items())
    actors = {}
    for k in ('Short',*score.TREES):
        layer = fresh('Short' if k=='Short' else 'Tree',registry['Soft28'])
        path,source = (old,ref) if k=='Short' else (parent,s)
        data = source['training'][k]
        fn = path/(k+'.pt')
        assert digest(fn)==data['weights'] and bridge.state(layer)==data['initial']
        layer.load_state_dict(torch.load(fn,map_location='cpu',weights_only=True))
        actors[k] = layer.eval().requires_grad_(False)
        assert bridge.state(layer)==data['final']
    corpus = root/'exp_00257/001_corpus'
    cfg = bind(corpus,SPEC,MODULES)
    selection = load(out/'source.json')
    assert selection['sources']==dict([SOURCE]) and selection['packet']==digest(out/'selection.npz')
    with np.load(out/'selection.npz') as z:
        cases['fresh'] = z['fresh']
        assert z['hits'].shape==(9216,5) and (~z['hits'].any(1)).sum()>=8192
    assert len(cases)==4 and all(v.shape==(8192,214) for v in cases.values())
    freq = np.asarray(load(corpus/'verified.json')['splits']['train']['frequencies'])
    pieces = [bytes.fromhex(z) for z in load(corpus/'pieces.json')]
    letters = np.array([any(65<=j<=90 or 97<=j<=122 for j in p) for p in pieces])
    masks = {k:score.groups(v,letters,freq) for k,v in cases.items()}
    cfg.update(f491=digest(parent/'verified.json'),source=digest(out/'source.json'),
               actors={k:bridge.state(v) for k,v in actors.items()},
               **{k:info[k] for k in ('f487','writer','models','leaf','checkpoints')})
    cfg['counts'] = {k:score.qualify(v) for k,v in masks.items()}
    return cfg,models,writer,leaf,registry,cases,masks,pilot,actors,ref,s


@torch.no_grad()
def main(mode,out,root):
    torch.cuda.set_per_process_memory_fraction(.42)
    cfg,models,writer,leaf,registry,cases,masks,pilot,actors,ref,s = sources(out,root)

    def check():
        subword_edgepack.frozen(cfg,models,writer,leaf,registry)
        for k,actor in actors.items():
            assert bridge.state(actor)==cfg['actors'][k]
            assert all(p.grad is None and not p.requires_grad for p in actor.parameters())

    check()
    score.checks()
    source = registry['Soft28']
    setup = out/'setup.json'
    folder = out/'probe' if mode=='preflight' else out
    folder.mkdir(exist_ok=True)
    verify = mode=='verify'
    if mode!='preflight':
        original = load(setup)
        assert all(original[k]==v for k,v in cfg.items())
    files,saved,panels = {},{},{}
    cfg['controls'] = {}
    for name,rows in cases.items():
        edges = io.records(folder,name,rows,models,writer,source,files,verify)
        panel = panels[name] = io.Panel(folder,name,rows,edges,models['B'],files,saved,verify)
        io.original(panel,actors)
        if name!='fresh':
            io.check_original(panel,ref,s)
        cfg['controls'][name] = edgemix_score.qualify(panel.cost,masks[name]['earlier'])
        print(name,'target counts',cfg['counts'][name],'raw evidence',cfg['controls'][name])
    if mode=='preflight':
        io.challenge(folder,pilot,models,writer,source,actors)
        check()
        n = sum(m['earlier'] for m in cfg['counts'].values())
        counts = dict(stories=32768,fresh=8192,earlier=n,original=24576,evidence=4,frozen=3,
                      bytes=512,causal=256,masks=4,decisions=3)
        cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})
        print('All prerequisites passed')
        return write(setup,cfg)
    assert all(original[k]==v for k,v in cfg.items())
    reports,routes = {},{}
    for name,panel in panels.items():
        io.complete(panel,actors,routes)
        reports[name] = score.assess(panel.cost,masks[name])
        print(name,reports[name]['tests'])
    check()
    summary = score.combine(reports)
    result = dict(setup=digest(setup),files=files,raw=saved,routes=routes,reports=reports,**summary)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print(summary)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
