"""F294. Independently enumerate all allowed packet purchases and reconstruct their text."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00282-subword-reopen.json'


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-11,rtol=0)


def archive(out,f257,f263,f279):
    cfg = load(out/'setup.json')
    data = load(out/'verified.json')
    assert data==load(out/'scores.json') and digest(out/'setup.json')==data['setup']
    spec = load(SPEC)
    assert digest(SPEC)==cfg['spec_sha256'] and digest(SPEC.with_suffix('.md'))==spec['plan_sha256']
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for a,g in zip(cfg['observations'],spec['input']+spec['control']+spec['measurement'],strict=True):
        assert a['group']==g['group'] and a['metric']==g['metric'] and a['count']>=g['min_count']
        assert g['op']=='==' and g['limit']==a['value']==0
    for n,folder in [(257,f257),(263,f263),(279,f279)]:
        assert cfg['f'+str(n)]==digest(folder/'verified.json')
    prior = load(f279/'verified.json')
    assert digest(f279/'Mean.pt')==prior['training']['weights'] and cfg['steps']==prior['training']['steps']
    assert digest(f279/'Trained.npz')==prior['raw']['Trained']
    assert digest(f257/'report.bin')==load(f257/'verified.json')['splits']['report']['sha']
    assert digest(f257/'pieces.json')==load(f257/'setup.json')['artifacts']['pieces.json']
    for k,h in data['raw'].items():
        assert digest(out/k)==h
    agreement = load(out/'agreement.json')
    assert set(agreement)=={'Root','Halves'}
    assert all(len(row)==2 and 0<=min(row)<=max(row)<=1e-9 for row in agreement.values())
    ids = np.fromfile(f257/'report.bin',dtype='<u2')[np.arange(512)[:,None]*3072+np.arange(256)]
    packed = np.fromfile(out/'source14.bin',dtype='u1').reshape(512,448)
    restored = np.unpackbits(packed,axis=1).reshape(512,256,14)@(2**np.arange(13,-1,-1))
    np.testing.assert_array_equal(restored,ids)
    np.testing.assert_array_equal(np.fromfile(out/'source16.bin',dtype='<u2'),ids.ravel())
    with np.load(out/'trace.npz') as f:
        trace = dict(f)
    with np.load(f279/'Trained.npz') as f:
        np.testing.assert_array_equal(f['ids'],ids)
        costs,pred = f['loss'],f['pred']
        sizes = {}
        for d in (2,3,4,5):
            width = 8<<d
            path = out/f'packets{width}.bin'
            wire = np.fromfile(path,dtype='u1').reshape(ids.size//width,1024)
            np.testing.assert_array_equal(wire,f['wire'+str(d)])
            sizes[width] = path.stat().st_size//512
            np.testing.assert_array_equal(trace[str(width)],pred[d,0])
        assert data['storage']==dict(raw14=448,raw16=512,adaptive=sizes[256]+sizes[64],
                                    halves=sizes[128]+sizes[64],comparison=sum(sizes.values()))
    for label,d,limit in [('Root',5,4),('Halves',4,2)]:
        mass,moment = trace[label+'Mass'],trace[label+'Moment']
        assert mass.shape==moment.shape==ids.shape and mass.min()>=1 and mass.max()<=10000
        assert np.isfinite(moment).all() and moment.max()<=0
        top,entropy = 1/mass,np.log2(mass)-moment/mass/np.log(2)
        close(top,trace[label+'Top'])
        close(entropy,trace[label+'Entropy'])
        assert entropy.max()<=np.log2(10000)+1e-10
        gap = costs[d,0]-np.log2(mass)
        assert gap.min()>=-1e-5 and abs(gap[pred[d,0]==ids]).max()<=1e-5
        scores = np.stack([x.reshape(-1,4,64).sum(2) for x in (1-top,entropy)])
        close(scores,trace[label+'Scores'])
        order = np.stack([np.lexsort((np.broadcast_to(np.arange(4),s.shape),-s),axis=1) for s in scores])
        np.testing.assert_array_equal(order,trace[label+'Order'])
        block = trace['64'].reshape(len(ids),4,64)
        for policy,ranks in zip(('Prob','Ent'),order,strict=True):
            want = np.take_along_axis(block,ranks[:,:limit,None],axis=1)
            np.testing.assert_array_equal(want,trace[label+policy+'Reads'])
        if label=='Root':
            want = np.take_along_axis(np.roll(block,256,axis=0),order[0,:,:,None],axis=1)
            np.testing.assert_array_equal(want,trace['DonorReads'])
        diag = data['starts'][label]['diagnostics']
        close(diag['observed'],(pred[d,0]!=ids).reshape(-1,4,64).sum(2).mean(0))
        close(diag['expected'],scores[0].mean(0))
        close(diag['entropy'],scores[1].mean(0))
        close(diag['net'],((pred[3,0]==ids).astype(int)-(pred[d,0]==ids)).reshape(-1,4,64).sum(2).mean(0))
        for item in diag['calibration']:
            mask = np.clip(np.floor(10*top),0,9)==item['bin']
            assert item['n']==mask.sum()
            close(item['prob'],top[mask].mean())
            close(item['observed'],(pred[d,0][mask]==ids[mask]).mean())
        assert sum(item['n'] for item in diag['calibration'])==ids.size
    return data,ids,trace


@lru_cache(maxsize=2)
def draws(n):
    return np.random.default_rng(2791).choice(n,size=(5000,n))


def paired(delta,record):
    ci = np.percentile(delta[draws(len(delta))].mean(axis=1),[2.5,97.5])
    close(delta.mean(),record['estimate'])
    close(ci,record['ci95'])
    return ci[0]>0


def per_row(pred,ids):
    matches = pred==ids
    return dict(token=matches.mean(1),leaf=matches.reshape(len(ids),32,8).all(2).mean(1),
                quarter=matches.reshape(len(ids),4,64).all(2).mean(1),block=matches.all(1))


def options(x,k):
    """Each feasible subset gets equal mass, regardless of the order of tied items."""
    subsets = list(combinations(range(4),k))
    valid = np.ones((len(x),len(subsets)),bool)
    if 0<k<4:
        cut = np.sort(x,axis=1)[:,4-k]
        for col,kept in enumerate(subsets):
            other = [j for j in range(4) if j not in kept]
            valid[:,col] = (x[:,kept].min(1)>=cut-1e-9)&(x[:,other].max(1)<=cut+1e-9)
    return valid/valid.sum(1,keepdims=True)


def recount(data,ids,trace):
    n = len(ids)
    plans = dict(Root=[256]*4,Halves=[128]*4,Left128=[128,128,64,64],
                 Right128=[64,64,128,128],Four64=[64]*4)
    plans.update({'Split'+str(j):[32 if i==j else 64 for i in range(4)] for j in range(4)})
    front = {}
    for name,row in plans.items():
        cost = sum(64/x for x in row)
        pred = np.hstack([trace[str(width)][:,64*i:64*i+64] for i,width in enumerate(row)])
        measures = per_row(pred,ids)
        rec = data['static'][name]
        assert rec['packets']==cost and rec['bytes']==1024*cost
        for k,x in measures.items():
            close(x.mean(),rec[k])
        front.setdefault(cost,{})[name] = measures['token']
    correct = trace['64']==ids
    for label,width,max_k in [('Root',256,4),('Halves',128,2)]:
        initial = trace[str(width)]
        start = initial==ids
        scores,h = trace[label+'Scores']
        net = (correct.astype(int)-start).reshape(n,4,64).sum(2)
        for k in range(max_k+1):
            budget = data['starts'][label]['budgets'][str(k)]
            price = 256//width+k
            assert budget['packets']==price and budget['bytes']==1024*price
            sets = list(combinations(range(4),k))
            masks = np.array([[i in subset for i in range(4)] for subset in sets])
            def alternatives(rows):
                trials = []
                for mask in masks:
                    chosen = np.where(np.repeat(mask,64),rows,initial)
                    trial = per_row(chosen,ids)
                    trial['gained'] = ((chosen==ids)&~start).sum(1)
                    trial['lost'] = ((chosen!=ids)&start).sum(1)
                    trials.append(trial)
                return {key:np.column_stack([y[key] for y in trials]) for key in trials[0]}
            ordinary,damage = alternatives(trace['64']),alternatives(np.roll(trace['64'],n//2,axis=0))
            rules = dict(Probability=scores,Entropy=h,Uniform=np.zeros_like(scores),Easy=-scores,
                         Shift=np.roll(scores,n//2,axis=0),Donor=scores,Oracle=net)
            for subset,mask in zip(sets,masks,strict=True):
                rules['Fixed'+str(sum(2**j for j in subset))] = np.tile(mask.astype(int),(n,1))
            assert set(rules)==set(budget['policies'])
            outcomes = {}
            for rule,x in rules.items():
                probs = options(x,k)
                rec = budget['policies'][rule]
                close(rec['opened'],(probs@masks).mean(0))
                close(rec['tied'],(probs.max(1)<1).mean())
                for metric,raw in (damage if rule=='Donor' else ordinary).items():
                    values = (probs*raw).sum(1)
                    close(values.mean(),rec[metric])
                    if metric=='token':
                        outcomes[rule] = values
            base = start.mean(1)
            close(outcomes['Uniform'],base+(correct.mean(1)-base)*(k/4))
            outcomes['Stop'] = base
            a = outcomes.pop('Probability')
            test = {key:paired(a-b,budget['paired'][key]) for key,b in outcomes.items()}
            controls = [paired(a-b,budget['frontier'][key]) for key,b in front[price].items()]
            assert all(controls)==budget['beats_static']
            denom = (outcomes['Oracle']-outcomes['Uniform']).mean()
            if denom>1e-12:
                close((a-outcomes['Uniform']).mean()/denom,budget['oracle_fraction'])
            else:
                assert budget['oracle_fraction'] is None
            if label=='Root' and k==1:
                checks = {key:test[key] for key in ('Uniform','Fixed1','Fixed2','Fixed4','Fixed8','Shift','Stop')}
                checks['size'] = (a-outcomes['Uniform']).mean()>=.01
                assert checks==data['checks']
                assert data['decision']==('success' if all(checks.values()) else 'negative')


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    recount(*archive(*map(Path,sys.argv[1:])))
    print('F294 CPU recount passed')
