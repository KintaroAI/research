"""F477. Compare wider or floating-point children at fixed transmitted bytes."""
from pathlib import Path
import sys
import numpy as np
import torch

import bitmerge_fit as training
import bitmerge_io as wire
import edgewidth_fit as fit
import edgewidth_io as io
import edgewidth_score as score
import envelope_io as fields
import listener_adapter as bridge
import subword_bitmerge as prior
import subword_chain as chain
from subword_common import HERE,bind,digest,fingerprint,load,observations,write

SPEC = HERE.parent/'tasks/00465-subword-edgewidth.json'
MODULES = prior.MODULES+['edgewidth_fit','edgewidth_io','edgewidth_score',
                         'subword_edgewidth','test_subword_edgewidth','audit477']
ARCHIVE = {'Tree':'Bit28','Latest':'Bit28Latest','Broken':'Bit28Broken','Direct':'Direct'}


def sources(root):
    path = root/'exp_00469/001_bitmerge'
    s = load(path/'verified.json')
    assert s==load(path/'scores.json') and s['setup']==digest(path/'setup.json')
    assert s['two']==dict(Direct='success',Fixed='negative',Tree='negative')
    old,models,writer,leaf,book,cases,tags,pilot,train,_ = prior.sources(path,root)
    assert all(load(path/'setup.json')[k]==v for k,v in old.items())
    cfg = bind(root/'exp_00257/001_corpus',SPEC,MODULES)
    cfg.update(f469=digest(path/'verified.json'),
               **{k:old[k] for k in ('source','stream','models','writer','leaf')})
    return cfg,models,writer,leaf,book,cases,tags,pilot,train,(path,s)


@torch.no_grad()
def replay(cfg,archive,models,leaf,book,cases,tags,banks):
    path,s = archive
    lm = models['B']
    scores = {k:{} for k in cases}
    files,saved = {},{}
    control = prior.raw(path,'verify',cases,tags,models,book,scores,files,saved)
    assert control==load(path/'setup.json')['controls']
    prior.evaluate(path,'Original',leaf,lm,cases,banks,scores,files,saved,True)
    use = {k:k for k in ('Original','Raw16','Raw62','Raw110','RawSwap2','Huffman')}
    for kind,label in ARCHIVE.items():
        meta = s['training'][kind]
        m = training.fresh(kind,leaf)
        assert meta['initial']==bridge.state(m)
        weights = path/(kind+'.pt')
        assert digest(weights)==meta['weights']
        m.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
        assert bridge.state(m)==meta['final']
        m.eval().requires_grad_(False)
        prior.evaluate(path,kind,m,lm,cases,banks,scores,files,saved,True)
        for suffix in ('','Swap'):
            use[label+suffix] = kind+'2'+suffix
    assert all(s['files'][k]==v for k,v in files.items())
    assert all(s['raw'][k]==v for k,v in saved.items())
    cfg['controls'] = {k:r['2'] for k,r in control.items()}
    cfg['replayed'] = dict(keys=use,packets=len(files),forecasts=len(saved))
    print('Replayed all required F469 packets and predictions. Raw gates passed.')
    return {k:{new:r[old] for new,old in use.items()} for k,r in scores.items()}


def setup_tests(out,leaf,lm,pilot,targets,archive):
    path,s = archive
    directory = out/'probe'
    directory.mkdir(exist_ok=True)
    latest = wire.messages(leaf.emit,pilot[:,1])
    for label in fit.FITS:
        layer = fit.fresh(label,leaf)
        if not layer.wide:
            ref = 'Direct' if layer.design=='Direct' else 'Tree'
            assert bridge.state(layer)==s['training'][ref]['initial']
        for tag,root in io.inputs(directory,label,layer,pilot,False,{}):
            assert torch.equal(root,latest), (label,tag)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            prefix = layer.message.receive(lm,latest,targets[:,:14])
        chain.causal(lm,prefix[:256],targets[:256,14:])
        fit.step_check(layer,lm,pilot,targets)
        print('Identity and update checked for',label)


def main(mode,out,root):
    torch.cuda.set_per_process_memory_fraction(.52)
    cfg,models,writer,leaf,book,cases,tags,pilots,train,archive = sources(root)
    score.checks()
    setup = out/'setup.json'
    if mode!='preflight':
        initial = load(setup)
        assert all(initial[k]==v for k,v in cfg.items())
    banks = {k:training.features(v[:,:192],models,writer) for k,v in cases.items()}
    prices = replay(cfg,archive,models,leaf,book,cases,tags,banks)
    pilot = training.features(pilots[:,96:192],models,writer)
    target = fields.numbers(pilots[:,192:])
    lm = models['B']
    if mode=='preflight':
        setup_tests(out,leaf,lm,pilot,target,archive)
        prior.frozen(models,writer,leaf,cfg)
        n = sum(v['old'] for v in cfg['controls'].values())
        counts = dict(stories=16384,pilot=512,offsets=len(train),old=n,
                      replay=16384,raw=2,updates=len(fit.FITS),bytes=16384,causal=256,decisions=3)
        cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})
        print('All prerequisites passed')
        return write(setup,cfg)
    assert all(initial[k]==v for k,v in cfg.items())
    verify = mode=='verify'
    labels = fields.numbers(train[:,96:])
    host = training.cache(train,models,writer)
    stamp = fingerprint(host.numpy())
    assert stamp==archive[1]['features']
    files,saved,fits = {},{},{}
    for name in fit.FITS:
        model,fits[name] = fit.fit(name,leaf,lm,host,labels,pilot,target,out,verify)
        io.evaluate(out,name,model,lm,cases,banks,prices,files,saved,verify)
        prior.frozen(models,writer,leaf,cfg)
        del model
        print(name,'complete. Peak memory in bytes',torch.cuda.max_memory_reserved())
    for design in fit.NEW:
        for item in ('params','initial'):
            assert len({fits[design+c][item] for c in fit.CONDITIONS})==1
    for control in ('Latest','Broken'):
        assert fits['Direct'+control]['initial']==archive[1]['training']['Direct']['initial']
    reports = {k:score.assess(v,tags[k]['2']) for k,v in prices.items()}
    totals = score.combine(reports)
    result = dict(setup=digest(setup),training=fits,features=stamp,files=files,raw=saved,
                  reports=reports,**totals)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print(totals)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
