"""F475. Verify single-name corrections against matched distributed suggestions."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_strength as prior
import recsa_vote as votes
from subword_common import HERE,load,write,digest,observations,stream


SPEC = HERE.parent/'tasks/00463-recsa-nominate.json'
ADDED = ['recsa_vote','recsa_nominate','test_recsa_nominate','audit475','recsa_splice']


def sources(args):
    cfg,mask,pairs,hist,raw,ref,training = prior.sources(*args[:-2])
    f257,f470 = args[-2:]
    s = load(f470/'verified.json')
    assert s==load(f470/'scores.json') and s['setup']==digest(f470/'setup.json')
    assert s['raw']==digest(f470/'outputs.npz')
    original = load(f470/'setup.json')
    assert all(original[k]==v for k,v in cfg.items())
    cfg['spec_sha256'] = digest(SPEC)
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in ADDED})
    cfg['f470'] = digest(f470/'verified.json')
    cfg['f257'] = digest(f257/'verified.json')
    lex = np.load(args[0]/'pairs.npz')['labels']
    text = stream(f257,'report')
    assert np.array_equal(mask,lex>0)
    return cfg,lex,text,pairs,hist,raw,ref,training


def train(data,lex,pilot):
    recent,copy = data['inputs'].transpose(1,0,2)
    inputs = recent,copy,data['addr']>=0
    w = data['log'][:,0]
    raw = data['raw'].transpose(1,0,2)
    x,z = votes.features(raw,w,inputs,lex,data['x'])
    cost = votes.endpoints(raw,w,data['y'],z,lex)
    for i,weight in enumerate([np.minimum(w,prior.before.gate.LIMIT),w]):
        p = cost[:,:2].numpy()
        np.testing.assert_allclose((1-weight)*p[:,0]+weight*p[:,1],data['prob'][:,i],atol=1.e-12)
    models,arrays = {},dict(features=x.numpy(),choice=z,cost=cost.numpy())
    for arm in votes.MODES:
        models[arm],trace = votes.learn(arm,x,z,cost,30 if pilot else 1000)
        g,m,sd = models[arm]
        arrays[arm+'_avg'] = m.numpy()
        arrays[arm+'_sd'] = sd.numpy()
        arrays[arm+'_curve'] = trace
        arrays.update({arm+'_'+k:v.numpy() for k,v in g.state_dict().items()})
        print(arm,trace[0].round(5),trace[-1].round(5),flush=True)
    return models,arrays


def summary(record,raw,mask):
    # Evaluate each at identical F465 decision boundaries and bootstrap indices.
    report = {}
    for arm in votes.MODES:
        temp = {}
        for label in ['ordinary','Lead4096','Lead16384','Gap4096','Gap16384']:
            for alias in prior.before.gate.WEIGHTS:
                for p in ('_','_permit'):
                    for suffix in ('','Shift'):
                        temp[label+p+alias+suffix] = record[label+p+arm+suffix]
        v = prior.before.score.measure(temp,raw,mask)['Ten']
        report[arm] = dict(result=v['Ten'],shift=v['TenShift'],advantage=v['advantage'],gates=v['gates'])
        print(arm,v['gates'])
    return dict(report,decision=report['Vote']['gates']['primary'])


def evaluate(models,lex,text,pairs,hist,raw,ref,pilot):
    records,support = {},{}
    for task,bits,w,y in prior.before.score.emit(hist,pairs,raw):
        inp = votes.context(task,pairs,hist,text)
        x,z = votes.features(bits,w,inp,lex,ref[task+'_features'])
        size = 128 if pilot else len(y)
        data = votes.forecast(bits[:,:size],w[:size],y[:size],x[:size],z[:size],models,lex,task!='ordinary')
        records.update({task+'_'+k:v for k,v in data.items()})
        support[task] = dict(available=int((z>0).sum()),answer=int(((z==y)&(z>0)).sum()),
                             eligible=int((lex[y]>0).sum()))
    if not pilot:
        return records,dict(summary(records,raw,lex[hist['target']]>0),support=support)


def main(mode,out,*args):
    torch.set_num_threads(1)
    cfg,lex,text,pairs,hist,raw,ref,training = sources(args)
    pilot = mode=='preflight'
    if pilot:
        prior.before.examples()
        votes.controls()
    else:
        old = load(out/'setup.json')
        assert all(old[k]==v for k,v in cfg.items())
        assert all(row['value']==0 for row in old['observations'])
    models,logs = train(training,lex,pilot)
    outcome = evaluate(models,lex,text,pairs,hist,raw,ref,pilot)
    if pilot:
        out.mkdir(exist_ok=True,parents=True)
        cfg['observations'] = observations(SPEC,dict(archive=(0,6),proposals=(0,5),before=(0,4),
                                           safety=(0,3),guards=(0,4),optimizer=(0,4)))
        write(out/'setup.json',cfg)
        print('Training, candidate, distribution and bound checks passed.')
        return
    assert mode in ('verify','run')
    records,report = outcome
    sha = prior.before.save(out,'outputs.npz',dict(logs,**records),mode=='verify')
    write(out/('verified.json' if mode=='verify' else 'scores.json'),dict(report,raw=sha,setup=digest(out/'setup.json')))


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
