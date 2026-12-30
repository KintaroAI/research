"""F383. Physically price prefixes of F376's retrieval list before evaluating costs."""
from pathlib import Path
import sys
import numpy as np
import torch

import audit383 as audit
import finalist_policy as policy
import subword_accept as prior
from subword_common import bind,digest,load,observations,write

SPEC = audit.SPEC
CODE = sorted(set(prior.CODE)|{'finalist_policy','subword_finalists','audit383','test_subword_finalists'})
clock = prior.clock
width = prior.width
unpack = prior.unpack
eq = np.testing.assert_array_equal


def inputs(data,cache):
    p,cfg,plans,fields,lm,m,initial = prior.inputs(data,cache)
    p[380] = data/'exp_00380/001_accept'
    audit.archives(p)
    assert all(load(p[380]/'setup.json')[k]==v for k,v in cfg.items())
    fresh = bind(p[257],SPEC,CODE)
    fresh.update(f380=audit.F380,frozen=cfg['frozen'])
    return p,fresh,plans,fields,lm,m,initial


def price(lm,x,q,ids,ref_obs,ref_prefix,k,t):
    """The reader only receives the leading k records. Compare to the archive afterward."""
    with width.tree.charge(t,'fetch'):
        past = x[ids[:,:k]].reshape(-1,64)
        group = np.repeat(q,k,axis=0)
    costs = clock('price',t,width.prior.old.price,lm,past,group).reshape(len(q),k,96)
    prefix = clock('reference',t,width.prior.prior.reference_cost,lm,q)
    rank,features = clock('signals',t,policy.signals,costs,prefix)
    eq(costs,ref_obs[:,:k])
    eq(prefix,ref_prefix)
    return rank,features


def labels(plan,final,rank):
    return {k:policy.old.correct(plan,final,r)[0] for k,r in rank.items()}


def eligibility(plan,winners):
    checks = {}
    for seed in policy.SEEDS:
        train,cal = policy.split(plan,seed)
        assert len(train)==2048 and len(cal)==512
        checks[str(seed)] = {k:int(y[train].sum()) for k,y in winners.items()}
    assert min(min(v.values()) for v in checks.values())>=100
    return checks


def preflight(out,p,cfg,plans,fields,lm):
    prior.audit.documents(p,plans)
    pilots = load(p[380]/'setup.json')['pilots']
    for row,tag in zip(pilots,('located-96','located'),strict=True):
        assert row['suffix']-max(row['full'],row[tag])>=.02
    earlier = unpack(p[380]/'f360.npz')
    rank = {name:policy.signals(earlier['observed'][:,:k],earlier['reference'])[0]
            for name,k in policy.READ.items()}
    eq(rank['Four'],earlier['rank'])
    support = labels(plans[0],earlier['final'],rank)
    fit = eligibility(plans[0],support)
    print('Minimum correct winners by budget', {k:min(v[k] for v in fit.values()) for k in policy.READ})
    current,_ = prior.later(p)
    x,q = prior.text(fields[1],plans[1])
    ids = width.probe.previous.gather(plans[1],current['final'])[:32]
    cost,ref = current['observed'][:32],current['reference'][:32]
    for k in (1,2,4):
        best,v = price(lm,x,q[:32],ids,cost,ref,k,{})
        changed = cost.copy()
        changed[:,k:] = 0.
        order = np.r_[np.arange(31,-1,-1),np.zeros(32,dtype=int)]
        j,z = policy.signals(changed[order,:k],ref[order])
        eq(best[order],j)
        eq(v[order],z)
        tied = np.ones_like(cost[:,:k])
        eq(policy.signals(tied,ref)[0],np.zeros(32))
        fake = np.arange(512,dtype=float)
        assert int((fake>policy.old.cutoff(fake)).sum())==25
        assert not (np.ones(512)>policy.old.cutoff(np.ones(512))).any()
    eq(best,current['rank'][:32])
    eq(v[:,0],current['gain'][:32])
    record = x[ids[np.arange(32),best]]
    recent = np.column_stack((record,q[:32]))
    truth = fields[1][0][plans[1]['query'][0,:32],256:]
    archive = unpack(p[376]/'read-W64.npz')
    forced = width.prior.old.story(lm,recent,truth)['cost']
    eq(forced,archive['priced'][:32])
    orig = unpack(p[380]/'choices.npz')['accepted-Price2'][:32]
    direct = width.prior.conditional(lm,recent,q[:32],truth,orig)
    eq(direct,np.where(orig[:,None],forced,width.prior.old.story(lm,q[:32],truth)['cost']))
    perturb = np.column_stack((recent,(truth[:,:-1]+1)%10000))
    new = width.prior.old.scoring.predict(lm,None,None,width.old.gpu(perturb),width.old.gpu(truth))['cost']
    eq(new[:,0],forced[:,0])
    assert not np.array_equal(new[:,1:],forced[:,1:])
    counts = dict(archives=4,stories=27008,paired=5376,split=len(fit),opportunity=1024,
                  prior=32,winners=min(min(v.values()) for v in fit.values()),
                  order=32,alignment=32,cutoffs=3,decision=policy.boundaries())
    cfg.update(pilots=pilots,fit=fit,observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))
    write(out/'setup.json',cfg)


def candidates(plan,fields,earlier,lm,timing):
    x,q = prior.text(fields,plan)
    ids = width.probe.previous.gather(plan,earlier['final'])
    ranks,features = {},{}
    for tag,k in policy.READ.items():
        t = timing[tag] = {}
        r,z = price(lm,x,q,ids,earlier['observed'],earlier['reference'],k,t)
        ranks[tag],features[tag] = r,z
        print('Checked candidate prices',len(ids),tag,t,flush=True)
    eq(ranks['Four'],earlier['rank'])
    eq(features['Four'][:,0],earlier['gain'])
    return ranks,features


def train(train_values,y,plan,extra):
    fitted = {}
    for seed in policy.SEEDS:
        train,cal = policy.split(plan,seed)
        current = {}
        for tag,k in policy.BUDGET.items():
            x = policy.matrix(tag,train_values,extra)
            current[tag] = policy.fit_rule(tag,x,y[policy.ROUTE[k]],train,cal)
        fitted[str(seed)] = current
    return fitted


def decide(features,extra,models,timing):
    decisions = {}
    for tag in policy.BUDGET:
        x = policy.matrix(tag,features,extra)
        main = clock(tag,timing,policy.apply,tag,x,models['3801'][tag])
        rest = [policy.apply(tag,x,models[str(i)][tag]) for i in policy.SEEDS[1:]]
        v,use = [np.stack(items) for items in zip(main,*rest,strict=True)]
        decisions[tag] = v
        decisions['accept-'+tag] = use
    return decisions


def replay_check(p,models,decisions):
    known = load(p[380]/'verified.json')['models']
    expected = unpack(p[380]/'choices.npz')
    for name,k in [('Four','Price2'),('Gain4','Gain'),('Initial4','Initial4'),('Joint4','Joint4')]:
        assert models['3801'][name]==known[k],(name,models['3801'][name],known[k])
        eq(decisions[name][0],expected[k])
        eq(decisions['accept-'+name][0],expected['accepted-'+k])
    print('F380 four-candidate models and choices exactly reproduced',flush=True)


def read(p,plan,fields,lm,final,rank,decisions,timing):
    x,q = prior.text(fields,plan)
    ids = width.probe.previous.gather(plan,final)
    y = fields[0][plan['query'].ravel(),256:]
    suffix = unpack(p[376]/'references.npz')['suffix']
    earlier = unpack(p[376]/'read-W64.npz')
    forced,values = {},{}
    for tag in policy.READ:
        t = timing[tag]
        with width.tree.charge(t,'pack'):
            addr = ids[np.arange(len(q)),rank[tag]]
            joined = np.column_stack((x[addr],q))
            use = decisions['accept-'+tag][0]
        direct = clock('read',t,width.prior.conditional,lm,joined,q,y,use)
        forced[tag] = clock('forced',t,width.prior.old.story,lm,joined,y)['cost']
        eq(direct,np.where(use[:,None],forced[tag],suffix[plan['query'].ravel()]))
        values[tag] = direct
        t['total'] = sum(v for k,v in t.items() if k!='forced')
    eq(forced['Four'],earlier['priced'])
    eq(forced['One'],earlier['first'])
    return forced,values,suffix


@torch.no_grad()
def main(mode,out,data,cache):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.12)
    p,cfg,plans,fields,lm,m,initial = inputs(data,cache)
    if mode=='preflight':
        out.mkdir(exist_ok=True,parents=True)
        return preflight(out,p,cfg,plans,fields,lm)
    setup = load(out/'setup.json')
    assert setup.pop('pilots') and all(row['value']==0 for row in setup.pop('observations'))
    fit_counts = setup.pop('fit')
    assert setup==cfg
    verify = mode=='verify'
    raw,timing = {},dict(train={},report={},decision={})
    def save(name,fields):
        raw[name] = width.old.reader.store(out,name,fields,verify)
    a,b = plans
    tr = unpack(p[380]/'f360.npz')
    fit_extra = unpack(p[380]/'train.npz')['features']
    rank,x = candidates(a,fields[0],tr,lm,timing['train'])
    y = labels(a,tr['final'],rank)
    assert eligibility(a,y)==fit_counts
    eq(x['Four'],fit_extra[:,:2])
    save('training',dict(**rank,**{'x-'+k:v for k,v in x.items()}))
    models = clock('fit',timing,train,x,y,a,fit_extra)
    test,_ = prior.later(p)
    extra = unpack(p[380]/'report.npz')['features']
    ranks,z = candidates(b,fields[1],test,lm,timing['report'])
    eq(z['Four'],extra[:,:2])
    save('report',dict(**ranks,**{'x-'+k:v for k,v in z.items()}))
    decisions = clock('acceptance',timing,decide,z,extra,models,timing['decision'])
    replay_check(p,models,decisions)
    save('choices',decisions)
    for tag in policy.READ:
        timing['report'][tag]['decision'] = timing['decision'][tag]
    # Only after all decisions are fixed can the evaluation targets be scored.
    forced,used,short = read(p,b,fields[1],lm,test['final'],ranks,decisions,timing['report'])
    save('forced',forced)
    save('direct',used)
    results = clock('summaries',timing,policy.scores,b,test['final'],ranks,decisions,forced,short)
    assert cfg['frozen']==width.old.writer.frozen((lm,m,initial))
    results.update(setup=digest(out/'setup.json'),raw=raw,models=models)
    if verify:
        assert results==load(out/'scores.json')
        write(out/'verified.json',results)
    else:
        write(out/'timings.json',timing)
        write(out/'scores.json',results)
    print('Primary',results['decision'],results['effects']['Two'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    main(sys.argv[1],*map(Path,sys.argv[2:]))
