"""F465. Train a gate for the value of a second view at different interruption priors."""
from pathlib import Path
import sys
import numpy as np
import torch
import recsa_limit as first
import recsa_permission as gate
import recsa_permission_data as sample
import recsa_permit_score as score
from subword_common import HERE,write,load,digest,observations,vector

SPEC = HERE.parent/'tasks/00453-recsa-permit.json'
ADDED = ['recsa_permission','recsa_permission_data','recsa_permit_score','recsa_permit',
         'test_recsa_permit','audit465','recsa_practice']


def examples():
    a = dict(gain=[.25,.02,.4],extra=[20,1,43],strict=90,reference=100)
    table = dict(Gap4096=a,Lead4096=a)
    base = dict(overall=[.002,0,.002],names=[.05,.01,.05])
    for n,upper,lo,expected in [(90,.05,1,'success'),(89,.05,1,'negative'),
                                  (90,.06,1,'inconclusive'),(90,.05,0,'inconclusive')]:
        result = gate.decide(dict(table,Gap4096=dict(a,strict=n,extra=[20,lo,43])),
            dict(base,names=[.05,0,upper]),[.005,.001,.01])
        assert result['primary']==expected and result['personal']=='success'
    x = torch.zeros(9,16,dtype=torch.double)
    assert (gate.standard(x)[1]>0).all()
    np.testing.assert_array_equal(vector(gate.net()).numpy(),vector(gate.net()).numpy())


def sources(args):
    cfg,reader,ref,old,names = first.sources(args[:-2])
    for key,root in zip(('f462','f446'),args[-2:]):
        r = load(root/'verified.json')
        assert r==load(root/'scores.json') and r['setup']==digest(root/'setup.json')
        if key=='f462':
            s = load(root/'setup.json')
            assert all(s[k]==v for k,v in cfg.items())
            assert r['raw']==digest(root/'outputs.npz')
            raw = dict(np.load(root/'outputs.npz'))
            assert first.report(raw,names[old['target']])=={k:v for k,v in r.items() if k not in ('raw','setup')}
        else:
            assert r['LearnedResume']['log']==digest(root/'LearnedResume-train.npz')
        cfg[key] = digest(root/'verified.json')
    cfg['spec_sha256'] = digest(SPEC)
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in ADDED})
    f441 = args[-8]
    lex = dict(np.load(f441/'pairs.npz'))
    lookup = first.before.previous.earlier.embed(f441)
    return cfg,reader,ref,old,names,raw,lex,lookup


def save(out,filename,data,verify):
    path = out/filename
    if verify:
        prior = np.load(path)
        assert set(data)==set(prior.files)
        for k,v in data.items():
            np.testing.assert_array_equal(v,prior[k])
    else:
        np.savez(path,**data)
    return digest(path)


def fit(data,steps):
    x,y = [torch.as_tensor(data[k]) for k in ('x','prob')]
    center,spread = gate.standard(x)
    log = dict(center=center.numpy(),spread=spread.numpy())
    trained = {}
    for k,w in gate.WEIGHTS.items():
        trained[k],log[k] = gate.train((x-center)/spread,y,w,steps)
        for name,v in trained[k].state_dict().items():
            log[k+'_'+name] = v.numpy()
        print(k,log[k][0].round(4),log[k][-1].round(4),flush=True)
    return trained,center,spread,log


def main(mode,out,*args):
    torch.set_num_threads(1)
    setup,reader,ref,old,names,raw,lex,lookup = sources(args)
    subset = torch.tensor(names,device='cuda')
    x,cut,meta = sample.inputs(args[0],args[-1],lex,ref)
    held = sample.COUNT
    out.mkdir(exist_ok=True,parents=True)
    frozen = [vector(k).clone() for k in (*reader,lookup)]
    pilot = mode=='preflight'
    if pilot:
        examples()
        ix = np.concatenate([np.arange(32)+i*held for i in range(3)])
        cases = sample.fitdata(x[ix],cut[ix],lex,lookup,reader,subset,True)
        nets,mu,sd,_ = fit(cases,50)
        for label,bits,w,y in score.emit(old,ref,raw):
            check = score.read(bits[:,:128],w[:128],y[:128],subset,label!='ordinary',nets,mu,sd)
            for k,anchor in [('Low',5),('Full',3)]:
                np.testing.assert_allclose(check[k],raw[label][anchor].reshape(-1,3)[:128],atol=1.e-10)
        setup['observations'] = observations(SPEC,dict(panel=(0,4),examples=(0,len(x)),causal=(0,3),
                                                       training=(0,3),baseline=(0,4),verdict=(0,4)))
        result = setup
        dest = 'setup.json'
    else:
        verify = mode=='verify'
        assert verify or mode=='run'
        earlier = load(out/'setup.json')
        assert all(earlier[k]==v for k,v in setup.items()) and all(o['value']==0 for o in earlier['observations'])
        data = dict(meta,**sample.fitdata(x,cut,lex,lookup,reader,subset))
        nets,mu,sd,log = fit(data,1000)
        fitted = save(out,'training.npz',dict(data,**log),verify)
        measures = score.score(score.emit(old,ref,raw),nets,mu,sd,subset,raw)
        sha = save(out,'outputs.npz',measures,verify)
        result = dict(score.measure(measures,raw,names[old['target']]),
                      setup=digest(out/'setup.json'),raw=sha,training=fitted)
        print('Primary',result['decision'])
        dest = 'verified.json' if verify else 'scores.json'
    assert all(torch.equal(vector(k),v) for k,v in zip((*reader,lookup),frozen))
    write(out/dest,result)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
