"""F494. Test F489 address delegation after changing all story identities."""
from pathlib import Path
from unittest.mock import patch
import sys

import numpy as np

import recsa_relay as old
import recsa_unseen as other
import recsa_requests as task
from subword_common import HERE,load,digest,write,observations,stream

SPEC = HERE.parent/'tasks/00482-recsa-delegate.json'
MODULES = list(dict.fromkeys(old.MODULES+other.MODULES+[
    'recsa_requests','recsa_delegate','test_recsa_delegate','audit494']))
eq = np.testing.assert_array_equal


def inputs(args):
    with patch.object(old,'SPEC',SPEC),patch.object(old,'MODULES',MODULES):
        cfg,panel,reader,senders,_,_ = old.sources(args[:-3])
    for n,root in zip((441,452,489),args[-3:],strict=True):
        manifest = load(root/'setup.json')
        report = load(root/'verified.json')
        assert report==load(root/'scores.json') and digest(root/'setup.json')==report['setup']
        assert digest(root/'outputs.npz')==report['raw']
        assert all(cfg['code'][k]==v for k,v in manifest['code'].items())
        assert manifest['device_id']==cfg['device_id']
        cfg[f'f{n}'] = digest(root/'verified.json')
        if n==441:
            assert manifest['pairs']==digest(root/'pairs.npz')
        if n==489:
            assert report['decision']['4096']['joint']=='success'
    f257 = args[0]
    subset = np.load(args[-3]/'pairs.npz')['labels']>0
    assert subset.sum()==404
    data = other.test.sample(panel,f257)
    source = np.load(args[-2]/'outputs.npz')
    for k,v in data.items():
        eq(source[k],v)
    overlap = np.intersect1d(data['chosen'],np.load(args[-6]/'predictions.npz')['chosen'])
    assert len(overlap)==0
    cfg['text'] = digest(f257/'report.bin')
    text = stream(f257,'report')[:120*16385].reshape(120,-1)
    eligible = int(subset[text[:,-32:]].sum())
    assert eligible>=100
    cfg['eligible'] = eligible
    return cfg,reader,senders,panel,data,text,subset


def qualify(args,reader,senders,panel,data,text,subset):
    from test_recsa_delegate import fixtures
    fixtures()
    saved = np.load(args[-1]/'outputs.npz')
    for name,case,_ in old.baseline.inputs(panel,args[0],args[-6]):
        if name not in ('Lead4096','Gap4096'):
            continue
        other.test.history(data,name,True)
        raw = task.placements(reader,senders,*(x[:8] for x in case),check=True)
        for k,value in raw.items():
            if name+'_'+k in saved:
                eq(value,saved[name+'_'+k][:8])
        for k in ['Relayweight','Displacedweight','Relaywhere','Nearbywhere',*[v+'scores' for v in task.PAIRED]]:
            eq(raw[k],saved[name+'_'+k][:8])
        print('Reproduced proposals and scores on eight',name,'stories')
    ordinary = task.plain(reader,senders,text[0],subset,True)
    eq(ordinary['tgt'][:,0],text[0,-32:])
    return observations(SPEC,dict(archives=(0,3),panel=(0,384),replay=(0,16),
                        coverage=(0,4),causal=(0,4),outcomes=(0,4),decisions=(0,4)))


def main(mode,out,*args):
    cfg,reader,senders,panel,data,text,subset = inputs(args)
    out.mkdir(parents=True,exist_ok=True)
    spec = out/'setup.json'
    if mode=='preflight':
        cfg['observations'] = qualify(args,reader,senders,panel,data,text,subset)
        write(spec,cfg)
        print('Archived evidence, hidden words, work, eligibility and decisions passed.',cfg['eligible'])
        return
    controls = load(spec)
    assert all(controls[k]==v for k,v in cfg.items()) and not any(i['value'] for i in controls['observations'])
    report,raw = {},dict(chosen=data['chosen'])
    comparison = np.zeros(384)
    for key in ('Lead','Gap'):
        x,q,cue = other.test.history(data,key+'4096')
        result = task.placements(reader,senders,x,q,cue,data['tgt'])
        raw.update({key+'_'+k:v for k,v in result.items()})
        report[key],vs = task.report(result)
        comparison += vs
        print(key,report[key],flush=True)
    batch = []
    for i,row in enumerate(text):
        batch.append(task.plain(reader,senders,row,subset))
        if i%10==9:
            print('Ordinary windows',i+1,flush=True)
    prices = {k:np.stack([r[k] for r in batch]) for k in batch[0]}
    raw.update({'Text_'+k:v for k,v in prices.items()})
    report['ordinary'] = task.ordinary(prices)
    report['combined'] = task.paired(comparison)
    report['decision'] = task.verdict(report['Lead'],report['Gap'],report['combined'],report['ordinary'])
    target = out/'outputs.npz'
    if mode=='run':
        with target.open('xb') as handle:
            np.savez(handle,**raw)
    else:
        with np.load(target) as prior:
            assert set(prior.files)==set(raw)
            for k,v in raw.items():
                eq(v,prior[k],strict=True)
    print(report['ordinary'],report['decision'])
    write(out/('scores.json' if mode=='run' else 'verified.json'),
          dict(report,setup=digest(spec),raw=digest(target)))


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
