"""F380. Fit and calibrate on F360. Bind every F376 decision before loading report costs."""
from pathlib import Path
import sys

import numpy as np
import torch

import accept_policy as policy
import audit380 as audit
import subword_width as width
from subword_common import bind,digest,load,observations,write

SPEC = audit.SPEC
CODE = sorted(set(width.CODE)|{'subword_accept','accept_policy','audit380','test_subword_accept'})
clock = width.clock
unpack = width.unpack
eq = np.testing.assert_array_equal


def inputs(data,cache):
    folder = data/'exp_00376/001_width'
    p,original,earlier,newer,lm,m,letters = width.inputs(folder,data,cache)
    p[376] = folder
    audit.archives(p)
    assert all(load(folder/'setup.json')[k]==v for k,v in original.items())
    cfg = bind(p[257],SPEC,CODE)
    state = torch.load(p[370]/'Random-0.pt',weights_only=True,map_location='cpu')
    eq(state['letters'].numpy(),letters)
    initial = width.model.fresh(state)
    initial.load_state_dict(state)
    initial.cuda().eval().requires_grad_(False)
    eq(initial.prior.cpu().numpy(),m.prior.cpu().numpy())
    cfg.update(f370=width.panel.F370,f376=audit.F376,frozen=width.old.writer.frozen((lm,m,initial)))
    plans = [unpack(p[360]/'bank-24576.npz'),unpack(folder/'bank.npz')]
    fields = [width.prior.panel.split(earlier,False),width.panel.split(newer,False)]
    return p,cfg,plans,fields,lm,m,initial


def text(fields,plan):
    x,bg = fields
    return np.vstack((x[:,:64],bg)),x[plan['query'].ravel(),160:256]


def vectors(p,test):
    source = p[376]/'trace.npz' if test else p[370]/'report-Random.npz'
    with np.load(source) as f:
        return {k:f[k] for k in ('keys','q','layout','summary')}


def trees(z,plan):
    return [((z['layout'][j],z['summary'][j]),z['keys'][ix]) for j,ix in enumerate(plan['bank'])]


def earlier(p,plan,fields,lm,t):
    x,q = text(fields,plan)
    z = vectors(p,False)
    bank = trees(z,plan)
    rank,paths = clock('f360-width64',t,width.learned,bank,z['q'],'W64')
    addr = width.probe.previous.gather(plan,rank)
    costs = clock('f360-price',t,width.prior.price,lm,x[addr],q)
    ref = clock('f360-ref',t,width.prior.prior.reference_cost,lm,q)
    chosen = width.tree.price(costs,ref,24576)
    audit.refusal(costs,ref,24576,chosen)
    return dict(final=rank,observed=costs,reference=ref,**chosen,**paths),z


def later(p):
    fixed = unpack(p[376]/'choice-W64.npz')
    with np.load(p[376]/'trace.npz') as f:
        fixed.update(reference=f['reference'])
    audit.refusal(fixed['observed'],fixed['reference'],24576,fixed)
    return fixed,vectors(p,True)


def prepare(initial,plan,fields,choice,z,t):
    x,q = text(fields,plan)
    addr = width.probe.previous.gather(plan,choice['final'])
    stored = clock('initial-store',t,width.encode,initial,x)
    query = clock('initial-query',t,width.encode,initial,q)
    a = clock('initial-cosine',t,policy.similarity,stored,query,addr)
    b = clock('learned-cosine',t,policy.similarity,z['keys'],z['q'],addr)
    rank,features = clock('features',t,policy.features,choice['observed'],choice['reference'],a,b)
    eq(rank,choice['rank'])
    eq(features[:,0],choice['gain'])
    return dict(keys=stored,q=query,initial=a,learned=b,features=features)


def prior_checks(p,m,lm,plan,fields):
    choice,z = later(p)
    x,q = text(fields,plan)
    keys,query = width.encode(m,x),width.encode(m,q)
    eq(keys,z['keys'])
    eq(query,z['q'])
    bank = plan['bank'][0]
    top = width.index.search(width.index.build(keys[bank]),keys[bank],query[:32],64)[2]
    eq(top,choice['final'][0,:32])
    observed = width.prior.price(lm,x[bank[top]],q[:32])
    reference = width.prior.prior.reference_cost(lm,q[:32])
    eq(observed,choice['observed'][:32])
    eq(reference,choice['reference'][:32])
    selected = width.tree.price(observed,reference,24576)
    for k,v in selected.items():
        eq(v,choice[k][:32])
    picked = bank[top[np.arange(32),selected['rank']]]
    context = np.column_stack((x[picked],q[:32]))
    targets = fields[0][plan['query'][0,:32],256:]
    with np.load(p[376]/'read-W64.npz') as f:
        eq(width.prior.old.story(lm,context,targets)['cost'],f['priced'][:32])
        eq(width.prior.conditional(lm,context,q[:32],targets,selected['accepted']),f['guard'][:32])
    perturbed = fields[0].copy()
    perturbed[:,256:] = (perturbed[:,256:]+1)%10000
    a,b = text((perturbed,fields[1]),plan)
    eq(a,x)
    eq(b,q)
    return choice,z


def damage(initial,plan,fields,choice,z):
    info = prepare(initial,plan,fields,choice,z,{})
    values = info['features']
    audit.signals(choice,info)
    idx = np.r_[np.arange(31,-1,-1),np.repeat(1,32)]
    rank,v = policy.features(choice['observed'][idx],choice['reference'][idx],
                             info['initial'][idx],info['learned'][idx])
    eq(v,values[idx])
    _,flip = policy.features(choice['observed'][idx],choice['reference'][idx],
                             info['initial'][idx],-info['learned'][idx])
    eq(flip[:,:6],v[:,:6])
    eq(flip[:,6],-v[:,6])
    assert np.all(flip[:,7]!=v[:,7])
    eq(rank,choice['rank'][idx])
    y,yes,no = policy.correct(plan,choice['final'],choice['rank'])
    assert y[yes].any() and not y[no].any()
    assert policy.cutoff(np.zeros(512))==0.
    assert policy.cutoff(np.arange(512.))==486.
    ex = np.random.default_rng(3803).normal(size=(128,8))
    for columns in policy.COLUMNS.values():
        rule = policy.fit(ex[:,columns],ex[:,0]>0)
        assert rule['residual']<1.e-6


def pilot(out,p,cfg,plans,fields,lm,m,initial):
    audit.documents(p,plans)
    tests = [load(p[i]/'setup.json')['pilot'] for i in (360,376)]
    for v,located in zip(tests,('located-96','located'),strict=True):
        assert v['suffix']-max(v['full'],v[located])>=.02
    a,b = plans
    width.previous(p,lm,m,unpack(p[360]/'panel.npz'))
    test,z = prior_checks(p,m,lm,b,fields[1])
    damage(initial,b,fields[1],test,z)
    fixed,_ = earlier(p,a,fields[0],lm,{})
    right,_,_ = policy.correct(a,fixed['final'],fixed['rank'])
    parts = policy.split(a)
    eligible = int(right[parts['fit']].sum())
    print('F360 fitting correct winners',eligible,'of 2048',flush=True)
    assert eligible>=100
    src = width.old.reader.store(out,'f360',fixed,False)
    counts = dict(archives=4,stories=27008,paired=5376,split=1536,opportunity=1024,prior=32,
                  reader=32,fit=eligible,order=32,features=32,cutoffs=4,decision=policy.checks())
    cfg.update(f360=src,pilots=tests,observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))
    assert cfg['frozen']==width.old.writer.frozen((lm,m,initial))
    write(out/'setup.json',cfg)


@torch.no_grad()
def main(mode,out,data,cache):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.12)
    p,cfg,plans,fields,lm,m,initial = inputs(data,cache)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return pilot(out,p,cfg,plans,fields,lm,m,initial)
    setup = load(out/'setup.json')
    assert setup.pop('pilots') and all(x['value']==0 for x in setup.pop('observations'))
    assert setup.pop('f360')==digest(out/'f360.npz') and setup==cfg
    verify = mode=='verify'
    raw,t = {},dict(train={},report={},scoring={})
    def save(k,fields):
        raw[k] = width.old.reader.store(out,k,fields,verify)
    a,b = plans
    if verify:
        fresh,_ = earlier(p,a,fields[0],lm,{})
        width.old.reader.store(out,'f360',fresh,True)
    train = unpack(out/'f360.npz')
    features = prepare(initial,a,fields[0],train,vectors(p,False),t['train'])
    right,_,_ = policy.correct(a,train['final'],train['rank'])
    split = policy.split(a)
    save('train',dict(**features,**split))
    models = clock('fit',t['train'],policy.learn,features['features'],right,split)
    print('Calibration openings', {k:v['open'] for k,v in models.items()},flush=True)
    fixed,z = later(p)
    inputs_ = prepare(initial,b,fields[1],fixed,z,t['report'])
    save('report',inputs_)
    picked = policy.decide(inputs_['features'],models,t['scoring'])
    save('choices',picked)
    # All report decisions are committed on disk before loading any continuation losses.
    short = unpack(p[376]/'references.npz')['suffix']
    reads = unpack(p[376]/'read-W64.npz')
    results = clock('replay',t,policy.evaluate,b,fixed,picked,reads,short)
    results.update(setup=digest(out/'setup.json'),raw=raw,models=models)
    assert cfg['frozen']==width.old.writer.frozen((lm,m,initial))
    if verify:
        assert results==load(out/'scores.json')
        write(out/'verified.json',results)
    else:
        write(out/'timings.json',t)
        write(out/'scores.json',results)
    print('Primary',results['decision'],results['methods']['Joint4'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    main(sys.argv[1],*map(Path,sys.argv[2:]))
