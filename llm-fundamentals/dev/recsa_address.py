"""F461. Contrast a true auxiliary address with a nearby displacement and no address."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_varied as control
import recsa_signals as aux
from recsa_varied import earlier,trial,train,coach,fit,plan
from subword_common import HERE,digest,load,write,observations,vector

SPEC = HERE.parent/'tasks/00449-recsa-address.json'
MODULES = control.MODULES+['recsa_signals','recsa_address','test_recsa_address','audit461']


def reference(query,levels,rot,end,addr):
    # Variable-length CPU walk. Explicit enumeration of the eligible candidates.
    result,active = [],list(range(64))
    for level in (2,1,0):
        top = end//(8**level)
        label = addr//(8**level)
        available = [i for i in active if i<=top]
        assert label in available and top in available and label<top
        scores = {}
        for j,number in enumerate(available):
            if level and number==top:
                continue
            c,s = rot[:,len(available)-1-j]
            a,b = np.split(query,2)
            scores[number] = np.dot(np.r_[c*a-s*b,c*b+s*a],levels[level][number])/8
        result.append(np.logaddexp.reduce(list(scores.values()))-scores[label])
        if level:
            ranked = sorted((i for i in scores if i!=label),key=scores.get,reverse=True)
            active = [8*i+j for i in sorted([label,top]+ranked[:6]) for j in range(8)]
    return np.array(result)


def synthetic():
    rng = np.random.default_rng(4612)
    q = rng.standard_normal(64)
    keys = [rng.standard_normal((n,64)) for n in (4096,512,64)]
    rot = rng.standard_normal((2,64,32))
    for pos,cue in [(4095,51),(2047,675),(370,135),(1050,770)]:
        for addr in (cue,cue^64):
            expected = reference(q,keys,rot,pos,addr)
            actual = aux.path(torch.tensor(q)[None],[torch.tensor(k) for k in keys],
                              torch.tensor(rot),torch.tensor(pos),torch.tensor(addr))
            np.testing.assert_allclose(actual.numpy(),expected,atol=1.e-10)


def summary(rows):
    a = earlier.area(rows)
    a['head'] = {key:int(rows[key+'_hit'][:,:,-1,0].sum()) for key in earlier.CASES}
    return a


def decide(start,intact,current,others,diffs):
    exposure = current['head']['Gap4096']
    ok = exposure>=64 and all(exposure-ref['head']['Gap4096']>=32 for ref in others)
    retained = all(current['all']*10>=9*ref['all'] and current['Lead4096']*10>=9*ref['Lead4096']
                   and current['long']-ref['long']<=.03 for ref in (start,intact))

    def score(task,goal,condition):
        if not condition or current[task]<goal or any(current[task]-x[task]<10 for x in others):
            return 'negative'
        return 'success' if min(d[task][1] for d in diffs)>0 else 'inconclusive'
    return dict(mechanism=score('Gap4096',10,ok),
                recovery=score('Gap4096',32,ok and retained),
                extension=score('Gap16384',20,True))


def limits():
    a = dict(Lead4096=80,all=300,long=2.,Gap4096=22,Gap16384=0,head={'Gap4096':32})
    b = dict(a,Gap4096=32,Lead4096=72,all=270,head={'Gap4096':64})
    d = dict(Gap4096=[.08,.02])
    for case,key,answer in [(b,'recovery','success'),(dict(b,all=269),'recovery','negative'),
            (dict(b,all=269),'mechanism','success'),(dict(b,head={'Gap4096':63}),'mechanism','negative')]:
        assert decide(a,a,case,[a,a],[d,d])[key]==answer
    assert decide(a,a,b,[a,a],[d,dict(Gap4096=[.08,0])])['recovery']=='inconclusive'


def real(model,pools,row,target,cue):
    inputs = row[None,:-1]
    altered = inputs.clone()
    altered[:,int(target):] = (altered[:,int(target):]+23)%10000
    trials = []
    fixed = vector(pools)
    state = {k:v.clone() for k,v in model.state_dict().items()}
    for label in (cue,cue^64):
        opt = fit.optimizer(model)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z,terms = aux.forward(model,pools,inputs,target-1,label)
            with torch.no_grad():
                base = train.forward(model,pools,inputs)
                changed,cost = aux.forward(model,pools,altered,target-1,label)
        assert torch.equal(base,z) and torch.equal(changed[:,:target],z[:,:target])
        assert torch.equal(cost,terms)
        terms.mean().backward()
        norm = model.layers[-1].qkv.weight.grad.norm()
        assert torch.isfinite(norm) and norm>0
        trials.append(terms.detach())
        del z,base,changed
        trace = aux.update(model,pools,opt,row,target,label,.00004)
        assert torch.isfinite(trace).all() and trace[3]>0
        fit.verify_params(model,state,pools,fixed)
        model.load_state_dict(state)
        model.zero_grad(set_to_none=True)
    assert not torch.equal(*trials)


def qualify(record,dev,pools,data,raw,batch,initial,f435,f446):
    synthetic()
    limits()
    for label in ('LearnedIntact','LearnedResume'):
        model = fit.ev.load_reader(train.savepoint(f446,label,plan.COUNT))
        for case in ('Lead4096','Gap4096'):
            for k,v in train.probe(model,pools,data,case).items():
                np.testing.assert_array_equal(v,raw[label][case+'_'+k])
    model = trial.loadstart(f435,'Learned')
    np.testing.assert_array_equal(train.validate(model,pools,dev),initial['LearnedLong']['validation'][-1])
    pos = record['target']-1
    cue = record['left']+128
    assert np.all(cue+record['gap']+record['b']-record['a']==pos+1)
    assert all(np.all((addr>=0)&(addr//64<pos//64)) for addr in (cue,cue^64))
    real(model,pools,batch[0],torch.tensor(pos[0]+1,device='cuda'),torch.tensor(cue[0],device='cuda'))
    return observations(SPEC,dict(anchors=(0,2),training=(0,plan.COUNT),noleak=(0,2),
                                  update=(0,2),labels=(0,6),verdict=(0,4)))


def main(mode,out,*args):
    setup,panel,models,data,initial,text,record,raw = control.sources(args,SPEC,MODULES)
    dev,report = train.evalrows(args[0])
    pools = models['Learned'][1]
    f435,f446 = args[-3],args[-1]
    verify = mode=='verify'
    if not verify:
        batch = torch.tensor(plan.batch(text,record,mode=='preflight')[1],device='cuda',dtype=torch.long)
    out.mkdir(parents=True,exist_ok=True)
    if mode=='preflight':
        setup['observations'] = qualify(record,dev,pools,data,raw,batch,initial,f435,f446)
        write(out/'setup.json',setup)
        print('Recovered F446. Passed causal address, gradient and reference tests.')
        return
    gate = load(out/'setup.json')
    assert all(gate[k]==v for k,v in setup.items()) and all(o['value']==0 for o in gate['observations'])
    assert mode in ('run','verify')
    stats = dict(setup=digest(out/'setup.json'),Plain=summary(raw['LearnedResume']))
    for arm in aux.ARMS:
        model = trial.loadstart(f435,'Learned')
        if not verify:
            assert not train.savepoint(out,arm,512).exists()
            aux.practice(out,arm,model,pools,batch,record,dev)
        raw[arm],log = coach.read(out,arm,model,pools,dev,report,panel,data,verify)
        scores = summary(raw[arm])
        stats[arm] = dict(log,**scores)
        print(arm,scores,flush=True)
    a,b = aux.ARMS
    stats['change'] = {ref:control.change(raw[ref],raw[a]) for ref in ('LearnedResume',b)}
    stats['outcomes'] = decide(initial['LearnedLong'],summary(raw['LearnedIntact']),
                               stats[a],[stats[b],stats['Plain']],list(stats['change'].values()))
    stats['decision'] = stats['outcomes']['recovery']
    write(out/('verified.json' if verify else 'scores.json'),stats)
    print(stats['outcomes'])


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
