"""F320. Recount current and archived readers and check the matched F314 schedule on CPU."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

from audit257 import digest, load
import audit292
import audit296 as base
import audit314 as dose

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00308-subword-tworeaders.json'


def teacher_digest(path):
    """Hash F259 tensors in registration order, followed by the nonpersistent rotary buffer."""
    state = torch.load(path,map_location='cpu',weights_only=True)
    h = sha256()
    for param in state.values():
        h.update(param.contiguous().numpy())
    freq = torch.arange(1024)[:,None] * 10000.**(-torch.arange(32)/32)
    h.update(freq.cos().numpy())
    h.update(freq.sin().numpy())
    return h.hexdigest()


def bindings(out,f257,f259,f263,f292,f296,f314):
    eight,earlier,one,old = dose.bindings(f314,f257,f259,f263,f292,f296)
    result,cfg = load(out/'verified.json'),load(out/'setup.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    assert cfg['f314']==digest(f314/'verified.json')
    assert cfg['teacher']==teacher_digest(f259/'Mean.pt')
    for k in ('f257','f259','f263','f292','f296','device','numpy','torch',
              'starts','rates','draws','positions','values','legacy'):
        assert cfg[k]==earlier[k]
    assert earlier['code'].items()<=cfg['code'].items()
    assert {'audit320','subword_tworeaders','test_subword_tworeaders'}<=cfg['code'].keys()
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    spec = load(SPEC)
    assert cfg['spec_sha256']==digest(SPEC) and spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    rules = spec['input']+spec['control']+spec['measurement']
    for g,row in zip(rules,cfg['observations'],strict=True):
        assert (g['group'],g['metric'])==(row['group'],row['metric'])
        assert g['op']=='==' and g['limit']==row['value']==0 and row['count']>=g['min_count']
    errors = load(out/'agreement.json')
    assert set(errors)=={'Dual'} and 0<=errors['Dual']<=1e-5
    for key in ('updates','prepared'):
        assert set(cfg[key])=={'Dual'}
    for key in ('updates','arms','streams','markers','judgments','damage','files','exposure'):
        assert set(result[key])=={'Dual'}
    return result,cfg,eight,earlier,one,old


def check_loss(log,first,info,expected):
    """Reconstruct the composite objective from the five text costs and cosine penalty."""
    assert log.shape==(info['steps'],8) and np.isfinite(log).all()
    assert (log[:,:6]>=0).all() and (log[:,1]>0).all() and (log[:,7]>=0).all()
    assert -.002<=log[:,6].min()<=log[:,6].max()<=2.002
    x = log.astype(np.float64)
    total = (x[:,2:6].sum(1)+2*x[:,6]+x[:,7])/4
    np.testing.assert_allclose(x[:,0],total,rtol=1e-6,atol=1e-6)
    # Before the first update the live tree sees the same IDs and weights as Eight.
    np.testing.assert_allclose(x[0,2:7],first[2:7],rtol=1e-5,atol=1e-5)
    np.testing.assert_allclose(x[0,7],x[0,2],rtol=1e-4,atol=1e-5)
    np.testing.assert_allclose([x[0,0],x[0,7],first[0]],
        [expected['loss'],expected['extra'],expected['ordinary']],rtol=1e-6,atol=1e-6)
    assert info['initial_loss']==x[0,0] and info['last100']==x[-100:].mean(0).tolist()


def trace(out,f314,info,cfg,seq,rates,eight):
    for k,ext in (('weights','.pt'),('log','-updates.npz'),('raw','.npz')):
        assert digest(out/('Dual'+ext))==info[k]
    n,h = info['steps'],info['history']
    assert n in (10000,30000) and 0<info['seconds']<=3300
    assert set(h)=={str(i) for i in (0,500,2000,5000,10000,20000,30000) if i<=n}
    assert h['0']==eight['history']['0']
    for scores in h.values():
        assert len(scores)==4 and all(0<=s['acc']<=1 and 0<=s['shuffle']<=1 for s in scores)
    stop = [h[k] for k in ('5000','10000')]
    stalled = all(t[1]['acc']-t[1]['shuffle']<.1 for t in stop)
    poor_leaf = all(t[0]['acc']<.8 for t in stop)
    assert (n==10000)==(stalled or poor_leaf)
    raw = dose.read(out/'Dual-updates.npz')
    np.testing.assert_array_equal(raw['starts'],seq[:n])
    np.testing.assert_array_equal(raw['rates'],rates[:n])
    with np.load(f314/'Eight-updates.npz',allow_pickle=False) as prior:
        check_loss(raw['log'],prior['log'][0],info,cfg['updates']['Dual'])


def schedule(out,f257,f263,f296,f314,result,cfg,eight,earlier,one,old,groups):
    train,starts,rates,pos,ids = base.inputs(f296,f257,f263,old,one)
    previous,matched,dual = one['updates']['Uniform'],eight['updates']['Eight'],result['updates']['Dual']
    assert previous['steps']==matched['steps']==30000
    assert old['updates']['Uniform']['initial']==earlier['updates']['Eight']['initial']==cfg['updates']['Dual']['initial']
    base.trace(f296,'Uniform',previous,old,f263,starts,rates)
    seq = np.arange(starts.size,dtype='i8').reshape(30000,32)
    base.trace(f314,'Eight',matched,earlier,f263,seq,rates)
    trace(out,f314,dual,cfg,seq,rates,matched)
    placements = dose.extra(dict(pos=pos,ids=ids))
    for key,data in [('positions','pos'),('values','ids')]:
        assert sha256(placements[data]).hexdigest()==cfg[key]
    counts,prepared = dose.exposure(train,starts,placements,30000,8)
    assert prepared==earlier['prepared']['Eight']==cfg['prepared']['Dual']
    base.check_exposure(f314,eight,'Eight',counts,groups)
    if dual['steps']!=30000:
        counts,h = dose.exposure(train,starts,placements,dual['steps'],8)
        assert h==prepared
    base.check_exposure(out,result,'Dual',counts,groups)


def retention(legacy,fresh,before,after,original):
    """Use integer counts for both absolute thresholds and both paired drops."""
    assert before.shape==after.shape==(2048,64)
    tokens = int(before.sum())-int(after.sum())
    exact = int(before.all(1).sum())-int(after.all(1).sum())
    return dict(legacy=100*legacy>=95*7808,fresh=100*fresh>=99*5239,
                tokens=100*tokens<=131072,exact=20*exact<=2048,original=original)


def main(out,f257,f259,f263,f292,f296,f314):
    result,cfg,eight,earlier,one,old = bindings(out,f257,f259,f263,f292,f296,f314)
    p = dose.read(f292/'panel.npz')
    stream = audit292.source(p,f257)
    groups = audit292.bands(p)
    schedule(out,f257,f263,f296,f314,result,cfg,eight,earlier,one,old,groups)
    ids = stream[768*np.arange(2048)[:,None]+np.arange(64)]
    eligible = groups['primary']
    sources = {'F259':(f296,one,f259/'Mean'),'Reference':(f296,one,f263/'Mean'),
               'Uniform':(f296,one,f296/'Uniform'),'Eight':(f314,eight,f314/'Eight'),
               'Dual':(out,result,out/'Dual')}
    banks,answers,lost,correct = {},{},{},{}
    first = dose.table(f259/'Mean.pt')
    for name,(folder,record,path) in sources.items():
        bank,marks = dose.check_marker(folder,name,record,p)
        banks[name] = bank
        if name=='F259':
            assert cfg['legacy']==one['streams'][name]['natural'][0]
            np.testing.assert_array_equal(bank['legacy'],bank['natural'][0])
            original = marks
            continue
        last = dose.table(path.with_suffix('.pt'))
        assert not np.array_equal(last,first)
        audit292.check_pair(record['damage'][name],p,original,marks,bank,first,last)
        missing = lost[name] = set(eligible[(original[0][eligible]>=24)&(marks[0][eligible]==0)])
        now = correct[name] = int(marks[2][eligible].sum())
        arm = record['arms'][name]
        pred = answers[name] = dose.report(path.with_suffix('.npz'),ids,arm)
        absolute = base.counts(ids,answers['Reference'],pred,groups)
        assert absolute==arm['tokens']
        if name=='Reference':
            assert len(missing)==old['card']['losses']==813
            assert arm['report']==load(f263/'verified.json')['arms']['Mean']
            continue
        assert arm['change']==dose.changes(lost['Reference'],missing)
        gate = base.decision(record['updates'][name]['steps'],len(lost['Reference']),len(missing),now,absolute)
        if name=='Uniform':
            assert len(missing)==274
        else:
            uniform = base.counts(ids,answers['Uniform'],pred,groups)
            assert arm['uniform']==uniform and arm['change_one']==dose.changes(lost['Uniform'],missing)
            checks = dose.relative(len(missing),len(lost['Uniform']),now,correct['Uniform'],uniform)
            gate.update(relative=checks,prefer=all(gate['checks'].values()) and all(checks.values()))
        assert gate==record['judgments'][name]
    base.cross_card(old,p,banks,f292)

    # One first occurrence per observed ID. Exclude the 22 additional Kate requests.
    target = stream[p['requests'][:7808]]
    mask = np.isin(target,eligible)
    assert np.unique(target).size==7808 and mask.sum()==5239
    legacy = int((banks['Dual']['legacy'][:7808]==target).sum())
    fresh = int(((banks['Dual']['natural'][0,:7808]==target)&mask).sum())
    assert legacy==result['arms']['Dual']['legacy']['all']['correct'] and fresh==correct['Dual']
    assert (banks['Eight']['legacy'][:7808]==target).sum()==36
    assert (answers['Eight'][3,0]==ids).all(1).sum()==1843
    checks = retention(legacy,fresh,answers['Eight'][3,0]==ids,answers['Dual'][3,0]==ids,
                       result['judgments']['Dual']['decision']=='success')
    assert all(type(x) is bool for x in result['retention'].values()) and checks==result['retention']
    assert result['decision']==('success' if all(checks.values()) else 'negative')
    print('F320 CPU recount passed',result['decision'],checks,'legacy',legacy,'fresh',fresh,
          'primary losses',{name:len(value) for name,value in lost.items()})


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    main(*map(Path,sys.argv[1:]))
