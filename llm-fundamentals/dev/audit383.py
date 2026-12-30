"""F383. Verify nested choices, calibrated optima and costs without the scoring code."""
from pathlib import Path
import sys
import numpy as np

import audit376
import audit380
from audit257 import digest,load
from audit325 import equal_summary
from audit329 import arrays

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00371-subword-finalists.json'
F380 = '571bd66fc7e9771cdf9c6592ef7688188b1f992e30b2455b9a68eebd40484aef'
eq = np.testing.assert_array_equal
near = audit380.near
TAGS = {'One':1,'Two':2,'Four':4,'Gain1':1,'Gain2':2,'Gain4':4,'Joint4':4,'Initial4':4}
SEEDS = [3801,*range(38301,38325)]


def archives(p):
    root = p[380]
    assert digest(root/'verified.json')==F380
    result = load(root/'verified.json')
    assert digest(root/'setup.json')==result['setup'] and result==load(root/'scores.json')
    cfg = load(root/'setup.json')
    assert cfg['f376']==audit380.F376 and cfg['f360']==digest(root/'f360.npz')
    for name,h in cfg['code'].items():
        assert digest(HERE/(name+'.py'))==h
    for k,h in result['raw'].items():
        assert digest(root/(k+'.npz'))==h


def matrices(source,info,saved,labels):
    price = source['observed']
    finalists = source['final'].reshape(len(price),4)
    rows = np.arange(len(price))
    cols,truth,coverage = {},{},{}
    for k,n in [('One',1),('Two',2),('Four',4)]:
        z = price[:,:n]
        total = z.sum(-1)
        sort_ix = np.argsort(total,axis=1,kind='stable')
        index = sort_ix[:,0]
        eq(saved[k],index)
        truth[n] = finalists[rows,index]==labels
        coverage[n] = (finalists[:,:n]==labels[:,None]).any(1)
        past = source['reference']-z[rows,index,32:]
        g = past.sum(1)
        price_gap = (past[:,32:].sum(1) if n==1 else
                     (z[rows,sort_ix[:,1]]-z[rows,index]).sum(1))
        near(saved['x-'+k],np.stack([g,price_gap],axis=1))
        cols[k] = saved['x-'+k]
        cols['Gain'+str(n)] = g[:,None]
    eq(cols['Four'],info[:,:2])
    cols['Initial4'] = info[:,[0,1,4,5]]
    cols['Joint4'] = info[:,[0,1,6,7]]
    return cols,truth,coverage


def check_models(models,choice,train,truth,yes,no,test):
    fit = {}
    for seed_ix,seed in enumerate(SEEDS):
        indices = np.random.default_rng(seed).permutation(1536)
        train_idx = np.concatenate((yes[indices[:1024]],no[indices[:1024]]))
        cal = no[indices[1024:]]
        fit[str(seed)] = {}
        for tag,n in TAGS.items():
            rule = models[str(seed)][tag]
            fitting = train[tag][train_idx]
            calibration = train[tag][cal]
            y = truth[n][train_idx]
            assert y.sum()>=100 and not truth[n][no].any()
            if tag in ['One','Two','Four']:
                fit[str(seed)][tag] = int(y.sum())
            if tag.startswith('Gain'):
                scores = test[tag][:,0]
                v = calibration[:,0]
            else:
                avg,sd = fitting.mean(0),fitting.std(0)
                near(rule['mean'],avg)
                near(rule['sd'],sd)
                beta = np.array(rule['beta'])
                assert len(beta)==len(avg)+1 and (sd>0).all()
                def score(x):
                    return ((x-avg)/sd*beta[1:]).sum(1)+beta[0]
                p = (.5+.5*np.tanh(score(fitting)/2.))-y.astype('f8')
                sl = beta[1:]+(p[:,None]*(fitting-avg)/sd).sum(0)
                maximum = max(np.abs(sl).max(),abs(p.sum()))
                assert maximum<1.e-6
                near(maximum,rule['residual'])
                scores,v = score(test[tag]),score(calibration)
            cut = sorted(v,reverse=True)[25]
            near(rule['threshold'],cut)
            assert rule['open']==int((v>cut).sum())<=25
            near(scores,choice[tag][seed_ix])
            eq(scores>cut,choice['accept-'+tag][seed_ix])
    return fit


def measure(v):
    assert v.shape==(3840,)
    rng = np.random.default_rng(3830)
    indices = rng.integers(3840,size=(5000,3840))
    return dict(estimate=v.mean(),ci95=np.percentile(v[indices].mean(1),[2.5,97.5]))


def recount(out,p,choices,plan,yes,no,y,cover):
    reads = arrays(out/'forced.npz')
    earlier = arrays(p[376]/'read-W64.npz')
    eq(reads['One'],earlier['first'])
    eq(reads['Four'],earlier['priced'])
    direct = arrays(out/'direct.npz')
    short = arrays(p[376]/'references.npz')['suffix'][plan['query'].ravel()]
    diffs,methods,effects = {},{},{}
    splits = [dict(seed=s) for s in SEEDS]
    for tag,n in TAGS.items():
        method = {1:'One',2:'Two',4:'Four'}[n]
        keep = choices['accept-'+tag]
        length = (95+127+159)*n+63+95
        gains = (short-reads[method]).mean(1)
        delta = np.where(keep,gains,0.)
        diffs[tag] = delta
        expanded = 7680*length+keep.sum(1)*191+(7680-keep.sum(1))*127
        for i,r in enumerate(splits):
            use = keep[i]
            r[tag] = dict(saved=delta[i,yes].mean(),harm=-delta[i,no].mean(),
                          right=(y[n]&use).sum(),wrong=use[no].sum(),logical=expanded[i])
        trial = short.copy()
        trial[keep[0]] = reads[method][keep[0]]
        if method==tag:
            eq(trial,direct[method])
        charged = 7680*length
        for selected,w in [(keep[0],191),(~keep[0],127)]:
            charged += int(np.ceil(selected.sum()/32))*32*w
        stats = dict(accepted=keep[0].sum(),logical=expanded[0],physical=charged)
        row = dict(coverage=cover[n][yes].sum(),winners=y[n][yes].sum(),cost=stats,forced=reads[method][yes].mean())
        for name,ix in [('present',yes),('missing',no)]:
            picked = ix[keep[0,ix]]
            right = picked[y[n][picked]]
            wrong = picked[~y[n][picked]]
            row[name] = dict(opened=len(picked),right=len(right),cost=trial[ix].mean(),
                    saved=gains[right].sum()/len(ix),wrong=gains[wrong].sum()/len(ix))
        methods[tag] = row
        effects[tag] = dict(saved=measure(delta[0,yes]),harm=measure(-delta[0,no]))
    for k in ['One','Two']:
        for r in splits:
            a,b = r[k],r['Four']
            a['point'] = (a['saved']>=.01 and a['saved']>.85*b['saved'] and
                          a['harm']<.005 and a['logical']<=.6*b['logical'])
        a,b = diffs[k][0],diffs['Four'][0]
        e = effects[k]
        e.update(floor=measure(a[yes]-.85*b[yes]),diff=measure(a[yes]-b[yes]),extra=measure(b[no]-a[no]))
        good = e['floor']['ci95'][0]>0 and e['saved']['ci95'][0]>0 and e['harm']['ci95'][1]<.005
        e['status'] = ('success' if good else 'inconclusive') if splits[0][k]['point'] else 'negative'
    for tag in ('One','Two','Four'):
        effects[tag]['margin'] = measure(diffs[tag][0,yes]-diffs['Gain'+str(TAGS[tag])][0,yes])
    correct = {k:choices['accept-'+k][0,yes]&y[TAGS[k]][yes] for k in ['Two','Four']}
    mask = correct['Four'].astype(int)+2*correct['Two'].astype(int)
    changes = {}
    for i,tag in enumerate(('neither','lost','added','kept')):
        pick = yes[mask==i]
        saved = (diffs['Two'][0,pick].sum()-diffs['Four'][0,pick].sum())/len(yes)
        changes[tag] = dict(n=len(pick),saved=saved)
    return dict(decision=effects['Two']['status'],methods=methods,effects=effects,
                changes=changes,suffix=short.mean(),splits=splits)


def main(out,data,cache):
    p = audit376.source(data/'exp_00376/001_width',data,cache)
    p.update({376:data/'exp_00376/001_width',380:data/'exp_00380/001_accept'})
    audit380.archives(p)
    archives(p)
    report = load(out/'verified.json')
    assert report==load(out/'scores.json') and report.pop('setup')==digest(out/'setup.json')
    cfg = load(out/'setup.json')
    assert cfg['f380']==F380 and cfg['spec_sha256']==digest(SPEC)
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for name,h in report.pop('raw').items():
        assert digest(out/(name+'.npz'))==h
    gates = load(SPEC)
    assert gates['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for rule,item in zip(gates['input']+gates['control']+gates['measurement'],cfg['observations'],strict=True):
        assert rule['group']==item['group'] and rule['metric']==item['metric']=='errors'
        assert rule['limit']==item['value']==0 and item['count']>=rule['min_count']
    assert cfg['frozen']==load(p[380]/'setup.json')['frozen']
    assert cfg['pilots']==load(p[380]/'setup.json')['pilots']
    plans = [arrays(p[360]/'bank-24576.npz'),arrays(p[376]/'bank.npz')]
    (label_a,yes_a,no_a),(label_b,yes_b,no_b) = audit380.documents(p,plans)
    a = arrays(p[380]/'f360.npz')
    b = arrays(p[376]/'choice-W64.npz')
    with np.load(p[376]/'trace.npz') as f:
        b['reference'] = f['reference']
    tx,y,_ = matrices(a,arrays(p[380]/'train.npz')['features'],arrays(out/'training.npz'),label_a)
    x,right,cover = matrices(b,arrays(p[380]/'report.npz')['features'],arrays(out/'report.npz'),label_b)
    assert cover[4][yes_b].sum()==1494 and right[4][yes_b].sum()==1264
    choices = arrays(out/'choices.npz')
    models = report.pop('models')
    expected = load(p[380]/'verified.json')['models']
    archived = arrays(p[380]/'choices.npz')
    for k,old in [('Four','Price2'),('Gain4','Gain'),('Joint4','Joint4'),('Initial4','Initial4')]:
        assert models['3801'][k]==expected[old]
        eq(choices['accept-'+k][0],archived['accepted-'+old])
    assert check_models(models,choices,tx,y,yes_a,no_a,x)==cfg['fit']
    print('Checked 25 split assignments, model optima, cutoffs and decisions',flush=True)
    reference = recount(out,p,choices,plans[1],yes_b,no_b,right,cover)
    for r,s in zip(report.pop('splits'),reference.pop('splits'),strict=True):
        equal_summary(r,s)
    equal_summary(report,reference)
    timing = load(out/'timings.json')
    for tag in ['One','Two','Four']:
        times = timing['report'][tag]
        assert min(times.values())>0
        near(times['total'],sum(v for k,v in times.items() if k not in ('forced','total')))
    print('Independent CPU accounting',reference['decision'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    main(*map(Path,sys.argv[1:]))
