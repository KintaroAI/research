"""F401. Recompute each probability by the likelihood of its complete prefix."""
from pathlib import Path
import sys
import numpy as np

from audit257 import digest,load
from audit325 import equal_summary
from audit329 import arrays
import audit395

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00389-subword-weightupdate.json'
PRIOR = dict(Calibrated=(.75,.0625),Equal=(.5,.5),Accepted=(.5,0.))
eq = np.testing.assert_array_equal
near = lambda a,b:np.testing.assert_allclose(a,b,rtol=0,atol=1.e-10)


def oracle(a,b,use,settings,adaptive):
    assert a.ndim==b.ndim==2 and a.shape==b.shape
    p = np.where(use,*settings)
    # Work in base-two log likelihood ratios. The current target is excluded.
    with np.errstate(divide='ignore'):
        logit = np.log2(p/(1-p))
    if adaptive:
        odds = logit[:,None]+np.column_stack([np.zeros(len(use)),np.cumsum(a-b,axis=1)[:,:-1]])
    else:
        odds = np.broadcast_to(logit[:,None],a.shape)
    prior = -np.logaddexp2(0.,-odds)
    complement = -np.logaddexp2(0.,odds)
    cost = -np.logaddexp2(complement-a,prior-b)
    if adaptive:
        with np.errstate(divide='ignore'):
            total = np.logaddexp2(np.log2(1.-p),np.log2(p)+a.sum(1)-b.sum(1))
        near(a.sum(1)-cost.sum(1),total)
        assert ((cost.sum(1)-a.sum(1))<=-np.log2(1.-p)+1.e-10).all()
    return cost,np.exp2(prior)


def validate(out,root):
    saved = load(out/'scores.json')
    assert saved==load(out/'verified.json') and saved.pop('setup')==digest(out/'setup.json')
    assert saved.pop('raw')==dict(predictions=digest(out/'predictions.npz'))
    cfg = load(out/'setup.json')
    assert digest(SPEC)==cfg['spec_sha256']
    spec = load(SPEC)
    assert spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for k,entry in zip(spec['input']+spec['control']+spec['measurement'],cfg['observations'],strict=True):
        assert entry['group']==k['group'] and entry['metric']==k['metric']=='errors'
        assert entry['value']==k['limit']==0 and entry['count']>=k['min_count']
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    folder = root/'exp_00395/001_streammix'
    assert digest(folder/'verified.json')==cfg['f395']
    _,source,fields = audit395.validate(folder,root)
    assert digest(source/'verified.json')==cfg['f389']
    assert load(source/'setup.json')['frozen'][0]==cfg['reader']
    audit395.recover(source,fields)
    return saved,fields,arrays(out/'predictions.npz')


def describe(x,use,full):
    seq = x.sum(1)
    result = dict(accept=seq[use].sum()/x.size,decline=seq[~use].sum()/x.size,
                  first=x[:,:16].mean(),last=x[:,16:].mean())
    if full:
        result.update(average=x.mean(),accepted=use.sum(),worst=-seq.min())
    else:
        result.update(mean=x.mean())
    return result


def replay(data,output,j,tag):
    mask = data[tag+'-accept'][j].ravel()
    a = data['suffix'][j].reshape(-1,32)
    b = data[tag+'-forced'][j].reshape(-1,32)
    methods,savings = {},{}
    for rule,initial in PRIOR.items():
        readers = len(mask) if initial[1]>0 else mask.sum()
        charged = (2*(95+127+159)+63+95+127)*len(mask)+readers*191
        for policy in ('Fixed','Update'):
            key = rule+policy
            score,weight = oracle(a,b,mask,initial,policy=='Update')
            near(output[tag+key][j].reshape(-1,32),score)
            near(output[tag+rule+'w'+policy][j].reshape(-1,32),weight)
            if key in ('CalibratedUpdate','AcceptedFixed'):
                archive = tag+('Soft' if policy=='Update' else 'Half')
                eq(output[tag+key][j],data[archive][j])
                eq(output[tag+rule+'w'+policy][j],data['w'+archive][j])
            gain = (a-score).reshape(2,3840,32)
            savings[key] = gain
            methods[key] = dict(positions=charged,present=describe(gain[0],mask[:3840],True),
                                missing=describe(gain[1],mask[3840:],True))
        eq(output[tag+rule+'Update'][j,:,:,0],output[tag+rule+'Fixed'][j,:,:,0])
    tests = [('Calibrated','CalibratedUpdate','CalibratedFixed'),
             ('Equal','EqualUpdate','EqualFixed'),('Accepted','AcceptedUpdate','AcceptedFixed'),
             ('StartUpdate','CalibratedUpdate','EqualUpdate'),('StartFixed','CalibratedFixed','EqualFixed'),
             ('Cheaper','AcceptedUpdate','CalibratedUpdate'),('DeclinesFixed','EqualFixed','AcceptedFixed'),
             ('DeclinesUpdate','EqualUpdate','AcceptedUpdate')]
    effects = {}
    columns = []
    for label,first,second in tests:
        diffs = savings[first]-savings[second]
        effects[label] = dict(present=describe(diffs[0],mask[:3840],False),
                              missing=describe(diffs[1],mask[3840:],False))
        columns.extend(diffs.mean(2))
    dataset = np.vstack(columns).T
    rng = np.random.default_rng(4011)
    bootstrap = np.vstack([dataset[rng.integers(3840,size=(50,3840))].mean(1) for _ in range(100)])
    limits = np.percentile(bootstrap,[2.5,97.5],axis=0)
    for i,(name,_,_) in enumerate(tests):
        effects[name]['present']['ci'] = limits[:,2*i]
        effects[name]['missing']['ci'] = limits[:,2*i+1]
    return dict(effects=effects,methods=methods)


def recount(data,output):
    gates = ['negative','inconclusive','success']
    result = {}
    assert len(output)==24
    for j,g in enumerate(('0','32','96')):
        row = result[g] = {tag:replay(data,output,j,tag) for tag in ('Tree','Rare')}
        test = row['Tree']['effects']['Calibrated']
        points = all(x['mean']>0 for x in test.values())
        lower = all(x['ci'][0]>0 for x in test.values())
        row['status'] = 'negative' if not points else ('success' if lower else 'inconclusive')
    return dict(gaps=result,decision=min((x['status'] for x in result.values()),key=gates.index))


def main(out,root):
    saved,data,output = validate(out,root)
    expected = recount(data,output)
    equal_summary(saved,expected)
    print('Independent CPU decision',expected['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    main(*map(Path,sys.argv[1:]))
