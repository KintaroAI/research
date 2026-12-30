"""F323. Change only the reader of earlier passages at fixed F301 addresses."""
from pathlib import Path
import sys

import numpy as np
import torch

import prefix_adapter
import prefix_probe
import retrieve_probe as probe
import subword_open as base
import subword_retrieve as ref
from subword_common import HERE,bind,digest,load,observations,write
from subword_consequence import frozen_hash
from subword_tree import Tree

SPEC = HERE.parent/'tasks/00311-subword-deploy.json'
MODULES = [*ref.MODULES,'subword_deploy','audit323','test_subword_deploy']
CONDITIONS = dict(All='ReadAll',Both='Both2Read',Recent='Recent2Read',Located='Located2Read')
REFERENCES = ('Full','Recent2Exact','Both2Read')


def inputs(f257,f258,f263,f284,f289,f293,f301,f314,f320):
    shared,*data = ref.inputs(f257,f258,f263,f284,f289,f293)
    meta = bind(f257,SPEC,MODULES)
    assert meta['device']==load(f301/'setup.json')['device']
    for name in ('f258','f263','f284','f289','f293','frozen'):
        meta[name] = shared[name]
    readers = {'Mean':f263,'Eight':f314,'Dual':f320}
    for i,path,name in [(301,f301,None),(314,f314,'Eight'),(320,f320,'Dual')]:
        setup,r = load(path/'setup.json'),load(path/'verified.json')
        assert r==load(path/'scores.json') and r['setup']==digest(path/'setup.json')
        for key in meta.keys()&setup.keys():
            if key.startswith('f') and key[1:].isdigit():
                assert setup[key]==meta[key]
        assert setup['f257']==meta['f257']
        for mod in meta['code'].keys() & setup['code'].keys():
            assert meta['code'][mod]==setup['code'][mod]
        meta[f'f{i}'] = digest(path/'verified.json')
        if name:
            record = r['updates'][name]
            assert r['decision']=='success' and record['raw']==digest(path/(name+'.npz'))
            assert record['weights']==digest(path/(name+'.pt'))
        else:
            for stem in ['orders',*['results-'+s for s in REFERENCES]]:
                assert r['raw'][stem]==digest(path/(stem+'.npz'))
    z = load(f293/'verified.json')
    assert z['raw']['results-MeanOpen']==digest(f293/'results-MeanOpen.npz')
    return meta,readers,*data[:-1]


def addresses(f301,cues):
    with np.load(f301/'orders.npz') as saved:
        ranks = dict(saved)
    choices = {name:index for name,index,_ in probe.scenarios(ranks,cues)}
    result = {k:choices[v] for k,v in CONDITIONS.items()}
    assert result['Both'].shape==(1,3072,2)
    assert result['Located'].shape==(1,1024,2)
    assert np.all(result['Recent']==np.array([6,7]))
    assert np.all(result['All']==np.arange(8))
    return result


def open_blocks(name,path,src):
    model = Tree('Mean')
    model.load_state_dict(torch.load(path/(name+'.pt'),map_location='cpu',weights_only=True))
    model = model.cuda().eval().requires_grad_(False)
    before = frozen_hash(model)
    source = ref.gpu(src.copy().reshape(-1,64))
    wire = prefix_adapter.encode('Mean',(model,None),source)
    source.zero_()
    del source
    assert wire.shape==(src.size//64,1024) and wire.dtype==np.uint8
    assert np.isfinite(wire.view('<f2')).all()
    def read(z):
        return base.receive(model,z,16,3)[1]
    ids = np.concatenate([read(z) for z in np.split(wire,len(wire)//2048)])
    np.testing.assert_array_equal(read(wire[::-96].copy()),ids[::-96])
    assert before==frozen_hash(model)
    return dict(wire=wire,ids=ids.reshape(-1,8,64))


def existing(f301):
    reference = {}
    for k in REFERENCES:
        with np.load(f301/('results-'+k+'.npz')) as a:
            reference[k] = dict(names=prefix_probe.hits(a['names'][0]).astype(float),
                                bits=-a['cost'][0].mean(-1))
    assert [v['names'].sum() for v in reference.values()]==[374,127,127]
    return reference


def paired(outcomes):
    pairs = [(reader+k,'Mean'+k) for reader in ('Eight','Dual') for k in CONDITIONS]
    pairs += [('EightAll','Full'),('EightBoth','Recent2Exact'),('EightBoth','Both2Read')]
    result = {}
    for a,b in pairs:
        result[a+'-'+b] = {k:probe.bootstrap({k:outcomes[a][k]-outcomes[b][k]})[k]
                           for k in (('names',) if a.endswith('Located') else ('names','bits'))}
    return result


def decision(pairs):
    gain = pairs['EightAll-MeanAll']['names']
    full = pairs['EightAll-Full']
    recent = pairs['EightBoth-Recent2Exact']
    success = (gain['estimate']>=.03 and gain['ci95'][0]>0 and
               full['names']['ci95'][0]>-.05 and full['bits']['ci95'][0]>-.01)
    useful = recent['names']['ci95'][0]>0 and recent['bits']['ci95'][0]>-.01
    return ('success' if success else 'negative'),useful


def check_limits():
    def assess(a=.03,b=.001,c=-.049,d=-.009,e=.001,f=-.009):
        def gap(v):
            return dict(ci95=[v,1.])
        return decision({'EightAll-MeanAll':dict(names=dict(estimate=a,**gap(b))),
                         'EightAll-Full':dict(names=gap(c),bits=gap(d)),
                         'EightBoth-Recent2Exact':dict(names=gap(e),bits=gap(f))})
    assert assess()==('success',True)
    for arg in [dict(a=.029),dict(b=0),dict(c=-.05),dict(d=-.01)]:
        assert assess(**arg)==('negative',True)
    for arg in [dict(e=0),dict(f=-.01)]:
        assert assess(**arg)==('success',False)


def replay(f293,record,y):
    with np.load(f293/'Mean.npz') as a:
        np.testing.assert_array_equal(record['wire'],np.concatenate([a['text'],a['names']]))
        np.testing.assert_array_equal(record['ids'].reshape(-1,512),np.concatenate([a['read'],a['restored']]))
    with np.load(f293/'results-MeanOpen.npz') as a:
        for key in ('pred','names','cost'):
            np.testing.assert_array_equal(a[key],y[key][0])


@torch.no_grad()
def main(mode,out,*paths):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    f293,f301 = paths[5:7]
    cfg,readers,lm,history,targets,labels,cues = inputs(*paths)
    choices = addresses(f301,cues)
    outcomes = existing(f301)
    full = outcomes['Full']['names'].astype(bool)
    original,tail = probe.parts(history)[0],history[:,-32:].copy()
    preflight,verify = mode=='preflight',mode=='verify'
    if preflight:
        out.mkdir(parents=True,exist_ok=True)
        check_limits()
        ref.baseline(lm,history,targets,labels,f293)
    else:
        old = load(out/'setup.json')
        assert old.pop('replayed') and old.pop('observations') and old==cfg
    raw,stats,opening = {},{},{}
    for name,path in readers.items():
        data = open_blocks(name,path,original)
        body = data['ids']
        if not preflight:
            raw[name] = base.store(out,name,data,verify)
        opening[name],copied = probe.opening(original,body,cues)
        for case,addr in choices.items():
            if preflight and (name,case)!=('Mean','All'):
                continue
            y = ref.evaluate(lm,addr,body,tail,targets,labels)
            if (name,case)==('Mean','All'):
                replay(f293,data,y)
            if preflight:
                continue
            key = name+case
            file = 'results-'+key
            raw[file] = base.store(out,file,y,verify)
            stats[key],outcomes[key] = probe.record(y,addr,targets,cues,copied,full)
            print(key,stats[key]['paired'],stats[key].get('bits'))
    assert frozen_hash(lm)==cfg['frozen']
    if preflight:
        checks = dict(prior=9,cases=2560,replay=3072,causal=32,isolation=3,decision=7)
        cfg.update(replayed=True,observations=observations(SPEC,{k:(0,v) for k,v in checks.items()}))
        return write(out/'setup.json',cfg)
    tests = paired(outcomes)
    status,useful = decision(tests)
    result = dict(setup=digest(out/'setup.json'),raw=raw,stats=stats,opening=opening,
                  paired=tests,decision=status,useful=useful)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==12
    main(sys.argv[1],*map(Path,sys.argv[2:]))
