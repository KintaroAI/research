"""F454. Practice on a balanced draw of intact and interrupted examples."""
import sys
from pathlib import Path
import numpy as np
import torch
import recsa_resume as trial
from recsa_resume import plan,earlier,fit,coach,train,fast,prompt
from subword_common import HERE,digest,load,stream,write,observations

SPEC = HERE.parent/'tasks/00442-recsa-varied.json'
MODULES = trial.MODULES+['recsa_varied','test_recsa_varied','audit454']


def mask():
    rng = np.random.default_rng(4541)
    chosen = np.concatenate([rng.permutation(128)<64 for _ in range(plan.COUNT//128)])
    return np.stack((chosen,~chosen))


def change(a,b):
    x,y = [earlier.measures(r) for r in [a,b]]
    return {k:earlier.interval((y[k]-x[k])*(1 if k in earlier.CASES else -1)) for k in y}


def decide(start,intact,resume,scores,against,extra):
    verdict = trial.decision(start,intact,scores,against)
    stable = all(10*scores['all']>=9*z['all'] and 10*scores['Lead4096']>=9*z['Lead4096']
                 and scores['long']-z['long']<=.03 for z in (start,intact))
    trade = (stable and scores['Gap4096']>=max(.8*resume['Gap4096'],10)
             and scores['Lead4096']>=resume['Lead4096']+10)
    verdict['trade'] = ('negative' if not trade else 'success' if extra['Lead4096'][1]>0 else 'inconclusive')
    return verdict


def combine(a,b):
    labels = ['negative','inconclusive','success']
    return {k:labels[min(labels.index(x[k]) for x in (a,b))] for k in a}


def example():
    s = dict(all=400,Lead4096=80,Gap4096=0,Gap16384=0,long=2.)
    r = dict(s,Lead4096=60,Gap4096=40)
    d = {k:[1,.01] for k in ('Lead4096','Gap4096','Gap16384')}
    a = decide(s,s,r,dict(s,Gap4096=32),d,d)
    b = decide(s,s,r,dict(s,Gap4096=31),d,d)
    c = decide(s,s,r,dict(s,Gap4096=32),d,dict(d,Lead4096=[1,0]))
    assert a['recovery']==a['trade']=='success' and a['extension']=='negative'
    assert b['trade']=='negative' and combine(a,b)==b and combine(a,c)['trade']=='inconclusive'


def sources(args,spec=SPEC,modules=MODULES):
    f435,f441,f446 = args[-3:]
    setup,panel,models = fast.base.sources(spec,modules,*args[:-5])
    earlier.archives(setup,*args[-5:-3])
    for label,f in [('f435',f435),('f441',f441),('f446',f446)]:
        src = load(f/'setup.json')
        prev = load(f/'verified.json')
        assert prev==load(f/'scores.json') and prev['setup']==digest(f/'setup.json')
        if label=='f446':
            assert src['spec_sha256']==digest(trial.SPEC)
            assert all(setup[k]==v for k,v in src.items() if k not in ['observations','code','spec_sha256'])
            assert all(setup['code'][k]==v for k,v in src['code'].items())
        if label=='f441':
            assert src['pairs']==digest(f/'pairs.npz')
        setup[label] = digest(f/'verified.json')
    data = prompt.make(panel,args[0])
    initial = load(f435/'verified.json')
    pairs = np.load(f441/'pairs.npz')['pairs'].astype('i8')
    text = stream(args[0],'train')
    record = plan.schedule(pairs,len(text))
    raw = {}
    for kind in ['Dense','Learned']:
        assert digest(f435/(kind+'Long-16384.pt'))==initial[kind+'Long']['states'][-1]
        for suffix in ['Intact','Resume']:
            k = kind+suffix
            assert digest(f446/(k+'-train.npz'))==prev[k]['log']
            assert digest(f446/(k+'.npz'))==prev[k]['raw']
            assert digest(train.savepoint(f446,k,plan.COUNT))==prev[k]['states'][-1]
            raw[k] = dict(np.load(f446/(k+'.npz')))
            log = np.load(f446/(k+'-train.npz'))
            for j,v in record.items():
                np.testing.assert_array_equal(v,log[j])
    return setup,panel,models,data,initial,text,record,raw


def verify_setup(models,data,initial,dev,batch,targets,choices,raw,f435,f446):
    example()
    assert choices.shape==(2,plan.COUNT) and (choices[0]!=choices[1]).all()
    assert (choices.reshape(2,-1,128).sum(2)==64).all()
    for kind,(_,pools) in models.items():
        for layout in ['Intact','Resume']:
            k = kind+layout
            model = fit.ev.load_reader(train.savepoint(f446,k,plan.COUNT))
            for case in ('Lead4096','Gap4096'):
                trial_scores = train.probe(model,pools,data,case)
                for key,value in trial_scores.items():
                    np.testing.assert_array_equal(value,raw[k][case+'_'+key])
            print('Reproduced F446',k,flush=True)
        model = trial.loadstart(f435,kind)
        np.testing.assert_array_equal(train.validate(model,pools,dev),initial[kind+'Long']['validation'][-1])
        for row in batch[:,0]:
            trial.checkstep(model,pools,row,targets[0])
    return observations(SPEC,dict(sources=(0,5),paired=(0,plan.COUNT),replay=(0,4),
                                  steps=(0,4),mixtures=(0,256),decisions=(0,3)))


def main(mode,out,*args):
    setup,panel,models,data,initial,text,record,raw = sources(args)
    dev,report = train.evalrows(args[0])
    f435,f446 = args[-3],args[-1]
    choices = mask()
    out.mkdir(parents=True,exist_ok=True)
    verify = mode=='verify'
    if not verify:
        original = plan.batch(text,record,check=mode=='preflight')
        batch = torch.as_tensor(original[choices.astype(int),np.arange(plan.COUNT)],device='cuda',dtype=torch.long)
        targets = torch.as_tensor(record['target'],device='cuda')
        del original
    if mode=='preflight':
        setup['observations'] = verify_setup(models,data,initial,dev,batch,targets,choices,raw,f435,f446)
        write(out/'setup.json',setup)
        print('F454 pairing, checkpoints, weighted steps and decisions passed.')
        return
    adm = load(out/'setup.json')
    assert all(adm[k]==v for k,v in setup.items()) and all(o['value']==0 for o in adm['observations'])
    assert verify or mode=='run'
    stats = dict(setup=digest(out/'setup.json'))
    for kind in ['Dense','Learned']:
        pools = models[kind][1]
        easy,hard = raw[kind+'Intact'],raw[kind+'Resume']
        verdicts = []
        for ix,suffix in enumerate(['First','Flip']):
            key = kind+suffix
            model = trial.loadstart(f435,kind)
            if not verify:
                assert not train.savepoint(out,key,512).exists()
                coach.practice(out,key,model,pools,batch[ix],targets,dict(record,interrupted=choices[ix]),dev)
            forecasts,info = coach.read(out,key,model,pools,dev,report,panel,data,verify)
            del model
            area = earlier.area(forecasts)
            a,b = change(easy,forecasts),change(hard,forecasts)
            verdicts.append(decide(initial[kind+'Long'],earlier.area(easy),earlier.area(hard),area,a,b))
            stats[key] = dict(info,**area,intact=a,resume=b,decision=verdicts[-1])
            print(key,area,verdicts[-1],flush=True)
        stats[kind] = combine(*verdicts)
    write(out/('verified.json' if verify else 'scores.json'),stats)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
