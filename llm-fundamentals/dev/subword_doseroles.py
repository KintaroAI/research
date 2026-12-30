"""F316. Compare the frozen four- and eight-substitution writers with F302 Uniform."""
from pathlib import Path
import sys

import numpy as np
import torch

import subword_roletransfer as old
import roletransfer_score as score
from subword_common import HERE,digest,load,observations,write

SPEC = HERE.parent/'tasks/00304-subword-doseroles.json'
MODULES = ('subword_doseroles','audit316','test_subword_doseroles')
FITS = ('Four','Eight')
SUFFIXES = ('fit','packets','margins','votes','fields')


def archive(path):
    record = load(path/'verified.json')
    assert record==load(path/'scores.json') and record['setup']==digest(path/'setup.json')
    return record,load(path/'setup.json')


def inputs(f257,f263,f285,f296,f297,f300,f302,f314):
    cfg,a,fit,parser,files,markers,records = old.inputs(f257,f263,f285,f296,f297,f300)
    reference,prior = archive(f302)
    assert prior.pop('observations') and prior==cfg
    assert reference['markers']==markers and reference['steps']==cfg['steps']
    assert cfg['steps']['Uniform']==30000
    for key in SUFFIXES:
        tag = 'Uniform-'+key
        assert digest(f302/(tag+'.npz'))==reference['raw'][tag]
    dose,setup = archive(f314)
    for k in ('device','f257','f263','f296'):
        assert cfg[k]==setup[k]
    base = load(f296/'setup.json')
    for k in ('f259','f292','starts','rates','draws','legacy'):
        assert setup[k]==base[k]
    for k,h in setup['code'].items():
        if k in cfg['code']:
            assert h==cfg['code'][k]
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg.update(spec_sha256=digest(SPEC),f302=digest(f302/'verified.json'),f314=digest(f314/'verified.json'))
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    files = dict(Uniform=files['Uniform'])
    markers = {k:markers[k] for k in ('F259','Reference','Uniform')}
    for k in ('steps','weights'):
        cfg[k] = dict(Uniform=cfg[k]['Uniform'])
    for name in FITS:
        info = dose['updates'][name]
        path = files[name] = f314/(name+'.pt')
        assert info['steps'] in (10000,30000) and digest(path)==info['weights']
        assert setup['updates'][name]['initial']==base['updates']['Uniform']['initial']
        for k in ('steps','weights'):
            cfg[k][name] = info[k]
        path = f314/(name+'-markers.npz')
        assert digest(path)==dose['markers'][name]
        with np.load(path,allow_pickle=False) as bank:
            pred = bank['pred']
            assert pred.shape==(10000,4,8)
            markers[name] = {word:int((pred[i]==i).sum())
                             for word,i in zip(old.cases.ACTORS,parser.actor,strict=True)}
    # The two legacy diagnostics always use F263, including for the Uniform comparison.
    legacy = score.learn(fit,old.read(f297/'keys-F263.npz'))
    assert score.fingerprints(legacy)==records[297]['weights']['F263']['held']
    return cfg,a,fit,parser,files,markers,reference,legacy


def check_parser(a,parser):
    for s in 'qpe':
        true = old.cases.event(a,s,a[s])
        clean = score.field_rows(s,true,true,parser)
        assert clean[:,0].all() and clean[:,2:].all() and not clean[:,1].any()
        i = 1 if s=='q' else 4
        for offset in (0,1,4,5):
            x = true.copy()
            if offset==0:
                x[:,[i,i+6]] = true[:,[i+6,i]]
            else:
                x[:,i+offset] = parser.actor[0]
            flags = score.field_rows(s,true,x,parser)
            assert not flags[:,0].any() and (flags[:,2]==(offset==4)).all()


def check_uniform(f302,reference,payload,summary):
    assert summary==reference['arms']['Uniform'] and summary['fields']['p']['correct']==1073
    assert set(payload)==set(SUFFIXES)
    for suffix,arrays in payload.items():
        name = 'Uniform-'+suffix
        assert old.reader.store(f302,name,arrays,True)==reference['raw'][name]


def judgment(steps,delta,expanded):
    """Enforce strict gains on the exact F302 grid of passages and half votes."""
    result = score.decision(steps,delta,expanded)
    for k,denominator,minimum in [('arguments',3072,308),('expanded',24576,1229)]:
        count = delta[k]['estimate']*denominator
        assert abs(count-round(count))<1.e-8
        assert result['checks'][k]==(round(count)>=minimum)
    return result


def main(mode,out,f257,f263,f285,f296,f297,f300,f302,f314):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    cfg,a,fit,parser,files,markers,reference,legacy = inputs(f257,f263,f285,f296,f297,f300,f302,f314)
    pre,verify = mode=='preflight',mode=='verify'
    if pre:
        from test_subword_doseroles import controls
        controls()
        old.ridge.controls(fit,a)
        check_parser(a,parser)
        out.mkdir(exist_ok=True,parents=True)
    else:
        prior = load(out/'setup.json')
        assert prior.pop('observations') and prior==cfg
    arms,paired,judgments,raw = {},{},{},{}
    for name in ('Uniform',*FITS):
        model = old.writer(files[name])
        if pre:
            old.donor(model,a)
            if name!='Uniform':
                del model
                continue
        payload,summary,rows,_ = old.evaluate(model,a,fit,parser,legacy)
        del model,_
        arms[name] = summary
        if name=='Uniform':
            check_uniform(f302,reference,payload,summary)
            baseline = rows
        else:
            diff = paired[name] = score.compare(a,baseline,rows)
            expanded = summary['ordinary']['scores']['Expanded']
            judgments[name] = judgment(cfg['steps'][name],diff,expanded)
            for suffix,arrays in payload.items():
                key = name+'-'+suffix
                raw[key] = old.reader.store(out,key,arrays,verify)
        print(name,'arguments',summary['fields']['p']['correct'],
              'expanded',summary['ordinary']['scores']['Expanded']['estimate'],
              'assisted',summary['assisted']['Expanded']['estimate'],judgments.get(name))
        del payload
    if pre:
        n = dict(sources=8,fit=sum(len(fit[k]) for k in 'qpe'),folds=8,uniform=len(a['p']),
                 donor=32,isolation=8,fields=len(a['p']),assisted=2*len(a['cells']),decision=8)
        cfg.update(observations=observations(SPEC,{k:(0,v) for k,v in n.items()}))
        return write(out/'setup.json',cfg)
    result = dict(setup=digest(out/'setup.json'),steps=cfg['steps'],arms=arms,markers=markers,
                  paired=paired,judgments=judgments,decision=judgments['Four']['decision'],raw=raw)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==11
    main(sys.argv[1],*map(Path,sys.argv[2:]))
