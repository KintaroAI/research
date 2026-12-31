"""F470. Compare absolute match strengths and return supervision on F465."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_permit as before
import recsa_absolute as signal
from subword_common import HERE,digest,load,write,observations


SPEC = HERE.parent/'tasks/00458-recsa-strength.json'
ADDED = ['recsa_strength','recsa_absolute','test_recsa_strength','audit470']


def sources(*args):
    spec = load(SPEC)
    assert spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg = dict(torch=torch.__version__,numpy=np.__version__,spec_sha256=digest(SPEC))
    for name,d in zip(('f441','f452','f459','f462','f465'),args,strict=True):
        s = load(d/'verified.json')
        assert load(d/'scores.json')==s and s['setup']==digest(d/'setup.json')
        if name=='f441':
            assert digest(d/'pairs.npz')==load(d/'setup.json')['pairs']
        else:
            assert digest(d/'outputs.npz')==s['raw']
        cfg[name] = digest(d/'verified.json')
    assert s['decision']=='negative' and s['training']==digest(args[-1]/'training.npz')
    old = load(args[-1]/'setup.json')
    cfg['code'] = {k:digest(HERE/(k+'.py')) for k in list(old['code'])+ADDED}
    assert all(cfg['code'][k]==v for k,v in old['code'].items())
    mask = np.load(args[0]/'pairs.npz')['labels']>0
    pairs,hist,raw,reference = [dict(np.load(d/'outputs.npz')) for d in args[1:]]
    train = np.load(args[-1]/'training.npz')
    return cfg,mask,pairs,hist,raw,reference,train


def fitted(train,pilot):
    log = {}
    models = {}
    obs = train['log'][:,:3]
    np.testing.assert_allclose(signal.weights(obs[:,1:]),obs[:,0],atol=1.e-12)
    y = torch.from_numpy(train['prob'])
    for name in ('Base',*signal.VARIANTS):
        x = signal.design(train['x'],obs[:,1:],name)
        model,curve = signal.fit(x,y,name,steps=25 if pilot and name!='Base' else 1000)
        m,avg,sd = model
        if name=='Base':
            np.testing.assert_allclose(curve,train['Ten'],rtol=0,atol=1.e-12)
            for key,v in m.state_dict().items():
                np.testing.assert_allclose(v.numpy(),train['Ten_'+key],atol=1.e-11)
        log[name+'_mean'],log[name+'_spread'] = avg.numpy(),sd.numpy()
        log[name+'_loss'] = curve
        for key,v in m.state_dict().items():
            log[name+'_'+key] = v.numpy()
        models[name] = model
        print(name,curve[0].round(5),curve[-1].round(5),flush=True)
    return models,log


def choices(bits,weight,y,mask,paired,permits):
    y = torch.from_numpy(y.astype('i8'))
    flag = torch.tensor(mask)
    answers = []
    for i in range(0,len(y),128):
        sl = slice(i,min(len(y),i+128))
        a,b = torch.as_tensor(bits[:,sl]).view(torch.bfloat16).double().softmax(-1)
        w = torch.as_tensor(weight[sl])
        _,c = before.gate.explain(a,b,w,flag)
        t = y[sl]
        foil = t.view(-1,2).flip(1).flatten() if paired else t
        rows = []
        for u in permits.values():
            m = before.gate.variants(w,torch.from_numpy(u[sl]))[:,None]
            p = torch.where(flag,(1-m)*a+m*c,a)
            assert abs(p.sum(1)-1).max()<1.e-10
            result = p.gather(1,t[:,None])[:,0]
            other = p.gather(1,foil[:,None])[:,0]
            rank = before.score.risk.order(p,t)
            rows.append(torch.stack((-result.log2(),rank,result>other),1))
        answers.append(torch.stack(rows).numpy())
    return dict(zip(permits,np.concatenate(answers,1),strict=True))


def evaluate(mask,pairs,hist,raw,ref,models,pilot):
    arrays,by_name = {},{}
    codes = dict(zip(before.gate.WEIGHTS,signal.VARIANTS,strict=True))
    for label,bits,w,y in before.score.emit(hist,pairs,raw):
        name = label+'_'
        extra = signal.evidence(label,pairs,hist)
        np.testing.assert_allclose(signal.weights(extra),w,atol=1.e-10)
        arrays[name+'scores'] = extra
        permits = {}
        for arm,model in models.items():
            x = signal.design(ref[name+'features'],extra,arm)
            out = signal.predict(model,x)
            if arm=='Base':
                np.testing.assert_allclose(out,ref[name+'permitTen'],atol=1.e-10)
            permits[arm] = out
            permits[arm+'Shift'] = np.roll(out,len(out)//2)
        cutoff = 64 if pilot else len(w)
        results = choices(bits,w[:cutoff],y[:cutoff],mask,label!='ordinary',permits)
        np.testing.assert_allclose(results['Base'],ref[name+'Ten'][:cutoff],atol=1.e-10)
        for arm in permits:
            arrays[name+arm] = results[arm]
            arrays[name+'permit'+arm] = permits[arm]
        for key,variant in codes.items():
            for suffix in ('','Shift'):
                for p in ('','permit'):
                    by_name[name+p+key+suffix] = arrays[name+p+variant+suffix]
    if pilot:
        return
    report = before.score.measure(by_name,raw,mask[hist['target']])
    summary = {}
    for key,arm in codes.items():
        item = report[key]
        summary[arm] = dict(result=item[key],shift=item[key+'Shift'],
                            advantage=item['advantage'],gates=item['gates'])
        print(arm,item['gates'],flush=True)
    return arrays,dict(summary,decision=report['decision'])


def main(mode,out,*args):
    torch.set_num_threads(1)
    setup,mask,pairs,hist,raw,ref,training = sources(*args)
    pilot = mode=='preflight'
    if pilot:
        before.examples()
        signal.controls()
    else:
        source = load(out/'setup.json')
        assert all(source[k]==v for k,v in setup.items())
        assert all(r['value']==0 for r in source['observations'])
    models,log = fitted(training,pilot)
    result = evaluate(mask,pairs,hist,raw,ref,models,pilot)
    if pilot:
        setup['observations'] = observations(SPEC,dict(stored=(0,5),scores=(0,5),initial=(0,4),
                                             reference=(0,3),decisions=(0,4),cost=(0,2)))
        out.mkdir(exist_ok=True,parents=True)
        write(out/'setup.json',setup)
        print('Reproduced F465 training, permissions, match weights and forecasts.')
        return
    assert mode in ('verify','run')
    arrays,report = result
    sha = before.save(out,'outputs.npz',dict(arrays,**log),mode=='verify')
    record = dict(report,raw=sha,setup=digest(out/'setup.json'))
    write(out/('verified.json' if mode=='verify' else 'scores.json'),record)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
