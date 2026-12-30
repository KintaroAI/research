"""F395. Check live addresses, per-word likelihoods, posterior and decisions independently."""
from pathlib import Path
import sys
import numpy as np

import audit386
import audit389
from audit257 import digest,load
from audit325 import equal_summary
from audit329 import arrays

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00383-subword-streammix.json'
eq = np.testing.assert_array_equal
near = audit386.near


def validate(out,root):
    scores = load(out/'verified.json')
    assert scores==load(out/'scores.json') and digest(out/'setup.json')==scores.pop('setup')
    assert scores.pop('raw')=={'views':digest(out/'views.npz')}
    setup = load(out/'setup.json')
    for k,v in setup['code'].items():
        assert digest(HERE/(k+'.py'))==v
    assert setup['spec_sha256']==digest(SPEC)
    spec = load(SPEC)
    assert digest(SPEC.with_suffix('.md'))==spec['plan_sha256']
    for k,row in zip(spec['input']+spec['control']+spec['measurement'],setup['observations'],strict=True):
        assert k['group']==row['group'] and k['metric']==row['metric']=='errors'
        assert k['limit']==row['value']==0 and row['count']>=k['min_count']
    active = root/'exp_00389/001_streambank'
    for num,src in [('389',active),('392',root/'exp_00392/001_donor')]:
        assert digest(src/'verified.json')==setup['pins'][num]
        prior = load(src/'verified.json')
        assert prior==load(src/'scores.json') and prior['setup']==digest(src/'setup.json')
        for k,h in prior['raw'].items():
            assert digest(src/(k+'.npz'))==h
    return scores,active,arrays(out/'views.npz')


def recover(active,values):
    meta,frames = audit389.reconstruct(False)
    rules = load(active/'setup.json')['rules']
    eq(arrays(active/'schedule.npz')['meta'],meta)
    counted = np.zeros((3,2,3840),int)
    for rotation in (0,1,2):
        for w,(banks,asks) in enumerate(frames):
            base = f'r{rotation}-w{w}'
            reads = arrays(active/(base+'-reads.npz'))
            q = asks.ravel()
            ix = np.arange(len(q))
            which = ix//asks.shape[1]
            missing = (which!=meta[q,1]).astype(int)
            part = (meta[q,3]+rotation)%3
            index = (part,missing,q)
            counted[index] += 1
            eq(values['query'][index],q)
            eq(values['delay'][index],meta[q,2])
            eq(values['missing'][index],missing)
            eq(values['gap'][index],np.array([0,32,96])[part])
            eq(values['suffix'][index],reads['suffix'])
            for b in range(2):
                eq(np.isin(asks[b],banks[b]),(meta[asks[b],1]==b))
            with np.load(active/(base+'-choices.npz')) as z:
                eq(z['live'][z['bank']],banks)
                eq(z['query'],asks)
                for tag,method in [('Tree','Two'),('Rare','Rare2')]:
                    rank,features = audit386.price_inputs(z[method+'-observed'],z['reference'])
                    decision = audit386.apply(features,rules[method])>rules[method]['threshold']
                    eq(rank,z[method+'-rank'])
                    eq(decision,z[method+'-accepted'])
                    eq(values[tag+'-accept'][index],decision)
                    addresses = z[tag.lower()].reshape(-1,4)[ix,rank]
                    eq(values[tag+'-record'][index],banks[which,addresses])
                    for field in ('direct','forced'):
                        eq(values[tag+'-'+field][index],reads[method+'-'+field])
    eq(counted,np.ones_like(counted))


def policies(suffix,forced,use):
    """Calculate each posterior from the cumulative prefix odds, without stepping the filter."""
    a,b = suffix,forced
    delta = a-b
    prior = np.where(use,.75,.0625)
    starts = np.log2(prior/(1-prior))
    odds = np.column_stack([np.zeros(len(use)),np.cumsum(delta,axis=1)])+starts[:,None]
    logpassage = -np.logaddexp2(0.,-odds)
    logrecent = -np.logaddexp2(0.,odds)
    live = -np.logaddexp2(logrecent[:,:-1]-a,logpassage[:,:-1]-b)
    soft = np.logaddexp2(np.log2(1-prior),np.log2(prior)+delta.sum(1))
    near((a-live).sum(1),soft)
    assert np.all(soft>=np.log2(1-prior)-1.e-10)
    half = np.where(use[:,None],1.-np.logaddexp2(-a,-b),a)
    hard = np.where(use[:,None],b,a)
    fixed = np.repeat(use[:,None].astype(float),33,axis=1)
    return dict(Hard=(hard,fixed),Half=(half,fixed*.5),Soft=(live,np.exp2(logpassage)))


def measure(data,j):
    gains,methods = {},{}
    for tag in ('Tree','Rare'):
        take = data[tag+'-accept'][j].ravel()
        base = data['suffix'][j].reshape(-1,32)
        forced = data[tag+'-forced'][j].reshape(-1,32)
        methods_expected = policies(base,forced,take)
        for k,(scores,weight) in methods_expected.items():
            name = tag+k
            near(data[name][j].reshape(-1,32),scores)
            near(data['w'+name][j].reshape(-1,32),weight[:,:-1])
            near(data['post'+name][j].ravel(),weight[:,-1])
            if k=='Hard':
                eq(scores,data[tag+'-direct'][j].reshape(-1,32))
            both = np.ones_like(take)
            opens = both if k=='Soft' else take
            recent = ~take if k=='Hard' else both
            positions = (2*(95+127+159)+63+95)*len(take)+191*opens.sum()+127*recent.sum()
            rec = methods[name] = dict(positions=positions)
            value = (base.sum(1)-scores.sum(1))/32
            gains[name] = value.reshape(2,3840)
            for role,start in [('present',0),('missing',3840)]:
                ix = np.arange(start,start+3840)
                now = data['delay'][j].ravel()[ix]==0
                assert now.sum()==1920
                op,shut = ix[take[ix]],ix[~take[ix]]
                rec[role] = dict(saved=value[ix].mean(),open=len(op),accept=value[op].sum()/3840,
                    decline=value[shut].sum()/3840,weight=weight[ix,31].mean(),posterior=weight[ix,32].mean(),
                    now=value[ix[now]].mean(),later=value[ix[~now]].mean(),
                    worst_open=-32*value[op].min(),worst_shut=-32*value[shut].min())
    return methods,gains


def recount(data):
    results = {}
    order = ['negative','inconclusive','success']
    for j,gap in enumerate(('0','32','96')):
        methods,gains = measure(data,j)
        rows = {}
        for key,a,b in [('Tree-Rare','TreeSoft','RareSoft'),('Soft-Hard','TreeSoft','TreeHard'),
                        ('Hard-Rare','TreeHard','RareHard'),('Half-Hard','TreeHalf','TreeHard'),
                        ('Soft-Half','TreeSoft','TreeHalf')]:
            rows[key] = gains[a]-gains[b]
        rows['Change'] = (gains['TreeSoft']-gains['TreeHard'])-(gains['RareSoft']-gains['RareHard'])
        x = np.column_stack([line.T for line in rows.values()])
        rng = np.random.default_rng(3951)
        resamples = np.concatenate([x[rng.integers(3840,size=(50,3840))].mean(1) for _ in range(100)])
        low,high = np.percentile(resamples,[2.5,97.5],axis=0)
        effects = {}
        for j,key in enumerate(rows):
            effects[key] = {role:dict(mean=x[:,2*j+b].mean(),ci=[low[2*j+b],high[2*j+b]])
                            for b,role in enumerate(('present','missing'))}
        result = results[gap] = dict(methods=methods,effects=effects)
        for task,key in [('primary','Tree-Rare'),('secondary','Soft-Hard')]:
            a,b = effects[key]['present'],effects[key]['missing']
            ok = a['mean']>0 and (b['mean']>=-.001 if task=='primary' else b['mean']>0)
            certain = a['ci'][0]>0 and b['ci'][0]>(-.001 if task=='primary' else 0)
            result[task] = 'negative' if not ok else 'success' if certain else 'inconclusive'
    decide = lambda k:min((v[k] for v in results.values()),key=order.index)
    return dict(gaps=results,decision=decide('primary'),secondary=decide('secondary'))


def main(out,root):
    scores,active,data = validate(out,root)
    recover(active,data)
    expected = recount(data)
    equal_summary(scores,expected)
    print('Independent CPU decisions',expected['decision'],expected['secondary'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    main(*map(Path,sys.argv[1:]))
