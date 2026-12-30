"""F380. Recheck data roles, scores, optima and utility with independent CPU formulas."""
from pathlib import Path
import math
import sys

import numpy as np

import audit360
import audit370
import audit376
from audit257 import digest,load
from audit325 import equal_summary
from audit329 import arrays
from audit352 import refusal

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00368-subword-accept.json'
F376 = '18d51bb2dc0fd2c12248ef41e913508128ad30ad47e125badca3229b66718d0a'
eq = np.testing.assert_array_equal
TAGS = ('Guard','Gain','Price2','Price4','Initial4','Joint4')


def near(a,b):
    np.testing.assert_allclose(a,b,atol=1.e-10,rtol=0)


def archives(p):
    src = p[376]
    assert digest(src/'verified.json')==F376
    result = load(src/'verified.json')
    assert result==load(src/'scores.json') and digest(src/'setup.json')==result['setup']
    cfg = load(src/'setup.json')
    assert cfg['source']==digest(src/'source.json') and cfg['f370']==audit376.panel.F370
    for k,sha in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==sha
    for k,sha in result['raw'].items():
        assert digest(src/(k+'.npz'))==sha
    for tag in ('Random-0','Random-4096'):
        assert digest(p[370]/(tag+'.pt'))==load(p[370]/'verified.json')['training']['hashes'][tag]


def documents(p,plans):
    docs = []
    for source,total in [(360,25856),(370,49152),(376,27008)]:
        rows = load(p[source]/'rows.json')
        current = {item['doc'] for group in rows.values() for item in group}
        assert len(current)==total
        assert all(group.isdisjoint(current) for group in docs)
        docs.append(current)
    rng = np.random.default_rng(3605)
    audit360.assignment(arrays(p[360]/'bank-6144.npz'),6144,rng)
    a = audit360.assignment(plans[0],24576,rng)
    b = audit376.assignment(plans[1])
    return a,b


def signals(choice,info):
    observed = choice['observed']
    ref = choice['reference']
    rank,_ = refusal(observed,ref,24576,choice)
    i = np.arange(len(rank))
    losing = np.arange(4)[None]!=rank[:,None]
    current = observed[i,rank]
    other = observed[losing].reshape(len(rank),3,96)
    gap = (other-current[:,None]).sum(2).min(1)
    tail = (other[:,:,32:]-current[:,None,32:]).sum(2).min(1)
    assert gap.min()>-1.e-9
    pieces = [(ref-current[:,32:]).sum(1),gap,(ref[:,32:]-current[:,64:]).sum(1),tail]
    for role in ('initial','learned'):
        cos = info[role]
        selected = cos[i,rank]
        margin = (selected[:,None]-cos[losing].reshape(len(rank),3)).min(1)
        pieces.extend((selected,margin))
    near(np.array(pieces).T,info['features'])


def load_keys(p,step):
    import torch
    state = torch.load(p[370]/f'Random-{step}.pt',weights_only=True,map_location='cpu')
    return {k:v.numpy() for k,v in state.items()}


def check_fields(out,p,plan,weights,earlier):
    if earlier:
        saved = arrays(p[370]/'report-Random.npz')
        data = arrays(p[360]/'panel.npz')
        details = arrays(out/'train.npz')
        choice = arrays(out/'f360.npz')
        saved.update(choice)
    else:
        saved = arrays(p[376]/'trace.npz')
        data = arrays(p[376]/'panel.npz')
        details = arrays(out/'report.npz')
        choice = arrays(p[376]/'choice-W64.npz')
        choice['reference'] = saved['reference']
    active = data['active'][256:]
    texts = np.vstack([active[:,:64],data['fill'][256:]])
    q = active[plan['query'].ravel(),160:256]
    for tag,source in [('initial',details),('learned',saved)]:
        x = audit370.compare_key(weights[tag],texts,source['keys'])
        y = audit370.compare_key(weights[tag],q,source['q'])
        sim = []
        for j,(bank,query,final) in enumerate(zip(plan['bank'],np.split(y,2),choice['final'],strict=True)):
            vec = x[bank]
            if tag=='learned':
                eq(audit376.branch(saved,'W64',vec,query,j),final)
            sim.append((vec[final]*query[:,None,:]).sum(-1))
        near(np.vstack(sim),details[tag])
    signals(choice,details)
    print('Rebuilt both candidate similarities and all price margins',len(q),flush=True)
    return details,choice


def winners(choice,rows):
    labels,yes,no = rows
    ids = choice['final'].reshape(-1,4)
    picked = np.take_along_axis(ids,choice['rank'][:,None],axis=1).ravel()
    truth = picked==labels
    assert not truth[no].any()
    return truth,yes,no


def score(models,train,y,yes,no,test,actual):
    shuffled = np.random.default_rng(3801).permutation(1536)
    fit = np.r_[yes[shuffled[:1024]],no[shuffled[:1024]]]
    cal = no[shuffled[1024:]]
    eq(fit,train['fit'])
    eq(cal,train['calibrate'])
    eq(yes[shuffled[1024:]],train['reserve'])
    assert y[fit].sum()>=100
    x = train['features']
    columns = {'Price2':[0,1],'Price4':[0,1,2,3],'Initial4':[0,1,4,5],'Joint4':[0,1,6,7]}
    for k in TAGS:
        spec = models[k]
        if k in columns:
            subset = x[:,columns[k]]
            mean = subset[fit].mean(0)
            sd = np.sqrt(((subset[fit]-mean)**2).mean(0))
            near(spec['mean'],mean)
            near(spec['sd'],sd)
            params = np.array(spec['beta'])
            assert len(params)==len(mean)+1 and sd.min()>0
            def predict(x):
                return params[0]+((x-mean)/sd*params[1:]).sum(1)
            z = predict(subset[fit])
            prob = .5*(1.+np.tanh(.5*z))
            errors = prob-y[fit].astype('f8')
            residual = params[1:]+(errors[:,None]*(subset[fit]-mean)/sd).sum(0)
            maximum = max(abs(errors.sum()),np.abs(residual).max())
            assert maximum<1.e-6 and spec['residual']<1.e-6
            near(maximum,spec['residual'])
            report = predict(test['features'][:,columns[k]])
            calibrate = predict(subset[cal])
        else:
            report = test['features'][:,0]
            calibrate = x[cal,0]
        t = math.log2(24576) if k=='Guard' else sorted(calibrate,reverse=True)[25]
        near(t,spec['threshold'])
        assert spec['open']==int((calibrate>t).sum())
        if k!='Guard':
            assert spec['open']<=25
        near(report,actual[k])
        eq(report>t,actual['accepted-'+k])


def draws(x):
    rng = np.random.default_rng(3802)
    sampled = rng.integers(3840,size=(5000,3840))
    means = x[sampled].mean(1)
    return dict(estimate=x.mean(),ci95=np.percentile(means,[2.5,97.5]))


def auc(score,correct):
    values = score[correct,None]-score[~correct]
    return ((values>0).sum()+.5*(values==0).sum())/values.size


def evaluation(p,rows,decision,plan):
    y,yes,no = rows
    rd = arrays(p[376]/'read-W64.npz')
    suffix = arrays(p[376]/'references.npz')['suffix']
    base = suffix[plan['query'].ravel()]
    methods,effects,diff = {},{},{}
    baseline = decision['accepted-Guard']
    for k in TAGS:
        use = decision['accepted-'+k]
        score = decision[k]
        deployed = base.copy()
        deployed[use] = rd['priced'][use]
        if k=='Guard':
            eq(deployed,rd['guard'])
        gain = (base-deployed).mean(1)
        diff[k] = gain
        row = dict(auc=auc(score,y),present_auc=auc(score[yes],y[yes]),quantiles={
                'right':np.percentile(score[y],[10,50,90]),'wrong':np.percentile(score[~y],[10,50,90])})
        for tag,ix in (('present',yes),('missing',no)):
            opened = ix[use[ix]]
            right = opened[y[opened]]
            wrong = opened[~y[opened]]
            row[tag] = dict(opened=len(opened),correct=len(right),added=len(right)-baseline[right].sum(),
                lost=(baseline[ix]&y[ix]&~use[ix]).sum(),right=gain[right].sum()/len(ix),
                wrong=gain[wrong].sum()/len(ix),cost=deployed[ix].mean())
        methods[k] = row
        effects['saved-'+k] = draws(gain[yes])
        effects['harm-'+k] = draws(-gain[no])
        if k!='Guard':
            effects['extra-'+k] = draws(diff['Guard'][no]-gain[no])
    for k in TAGS[:-1]:
        effects['Joint4-'+k] = draws(diff['Joint4'][yes]-diff[k][yes])
    gains = [effects['Joint4-'+k] for k in ('Guard','Price4','Initial4')]
    saved,harm = effects['saved-Joint4'],effects['harm-Joint4']
    point = min(z['estimate'] for z in gains)>0 and saved['estimate']>=.005 and harm['estimate']<.005
    bound = min(z['ci95'][0] for z in gains+[saved])>0 and harm['ci95'][1]<.005
    result = ('success' if bound else 'inconclusive') if point else 'negative'
    return dict(suffix=suffix.mean(),priced=y.sum(),decision=result,methods=methods,effects=effects)


def main(out,data,cache):
    root = data/'exp_00376/001_width'
    p = audit376.source(root,data,cache)
    p[376] = root
    archives(p)
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result.pop('setup')==digest(out/'setup.json')
    cfg = load(out/'setup.json')
    assert cfg['f360']==digest(out/'f360.npz') and cfg['f376']==F376
    assert cfg['f370']==audit376.panel.F370 and cfg['spec_sha256']==digest(SPEC)
    assert cfg['pilots']==[load(p[i]/'setup.json')['pilot'] for i in (360,376)]
    assert cfg['frozen'][:2]==load(root/'setup.json')['frozen']
    for pilot,tag in zip(cfg['pilots'],['located-96','located'],strict=True):
        assert pilot['suffix']-max(pilot['full'],pilot[tag])>=.02
    spec = load(SPEC)
    assert digest(SPEC.with_suffix('.md'))==spec['plan_sha256']
    for k,sha in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==sha
    for k,sha in result.pop('raw').items():
        assert digest(out/(k+'.npz'))==sha
    for rule,r in zip(spec['input']+spec['control']+spec['measurement'],cfg['observations'],strict=True):
        assert r['metric']==rule['metric']=='errors' and r['group']==rule['group']
        assert r['value']==rule['limit']==0 and r['count']>=rule['min_count']
    plans = arrays(p[360]/'bank-24576.npz'),arrays(root/'bank.npz')
    a,b = documents(p,plans)
    w = dict(initial=load_keys(p,0),learned=load_keys(p,4096))
    train,choice = check_fields(out,p,plans[0],w,True)
    test,final = check_fields(out,p,plans[1],w,False)
    decisions = arrays(out/'choices.npz')
    score(result.pop('models'),train,*winners(choice,a),test,decisions)
    check = evaluation(p,winners(final,b),decisions,plans[1])
    equal_summary(result,check)
    print('Independent CPU audit of fitted scores and deployed costs',check['decision'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    main(*map(Path,sys.argv[1:]))
