"""F296. CPU recount from upstream IDs, schedules, serialized choices and weights."""
from hashlib import sha256
import math
from pathlib import Path
import sys
import numpy as np
import torch

from audit257 import digest,load
import audit263
import audit292

SPEC = Path(__file__).resolve().parent.parent/'tasks/00284-subword-prevention.json'
FITS = ('Uniform','Freeze')


def bindings(out,f257,f259,f263,f292):
    setup = load(out/'setup.json')
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    plan = load(SPEC)
    assert setup['spec_sha256']==digest(SPEC) and plan['plan_sha256']==digest(SPEC.with_suffix('.md'))
    assert '4090' in setup['device'] and setup['device']==load(f263/'setup.json')['device']
    for k,h in setup['code'].items():
        assert digest(SPEC.parent.parent/'dev'/(k+'.py'))==h
    for g,o in zip(plan['input']+plan['control']+plan['measurement'],setup['observations'],strict=True):
        assert (g['group'],g['metric'])==(o['group'],o['metric'])
        assert g['limit']==o['value']==0 and o['count']>=g['min_count']
    for tag,path in zip(('f257','f259','f263','f292'),(f257,f259,f263,f292),strict=True):
        assert setup[tag]==digest(path/'verified.json')
        old = load(path/'verified.json')
        assert old==load(path/'scores.json') and old['setup']==digest(path/'setup.json')
        if tag=='f257':
            for name,h in load(path/'setup.json')['artifacts'].items():
                assert digest(path/name)==h
            for name,data in old['splits'].items():
                assert digest(path/(name+'.bin'))==data['sha']
        elif tag=='f292':
            for name,h in old['raw'].items():
                assert digest(path/(name+'.npz'))==h
        else:
            for k,ext in [('weights','.pt'),('raw','.npz'),('log','-updates.npz')]:
                if k=='log' and tag=='f259':
                    continue
                assert digest(path/('Mean'+ext))==old['updates']['Mean'][k]
    agreement = load(out/'agreement.json')
    assert set(agreement)=={'Reference',*FITS} and max(agreement.values())<=1e-5
    assert setup['archive_error']<=1e-5
    assert setup['updates']['Freeze']['initial']==setup['updates']['Uniform']['initial']
    for name,h in result['markers'].items():
        assert digest(out/(name+'-markers.npz'))==h
    return result,setup


def inputs(out,f257,f263,cfg,result):
    train = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    assert len(train)==396669301
    expected = np.random.default_rng(2631).integers(0,len(train)-63,size=960000).reshape(-1,32)
    def rate(i):
        return .00025*i/1000 if i<=1000 else .000025+.0001125*(1+math.cos(math.pi*(i-1000)/29000))
    rates = np.array([rate(i) for i in range(1,30001)],dtype='<f4')
    with np.load(f263/'Mean-updates.npz') as f:
        np.testing.assert_array_equal(expected,f['starts'])
        np.testing.assert_array_equal(rates,f['rates'])
    assert cfg['starts']==sha256(expected).hexdigest() and cfg['rates']==sha256(rates).hexdigest()
    rng = np.random.default_rng(2961)
    pos = rng.integers(0,64,size=960000).reshape(-1,32)
    ids = rng.integers(0,10000,size=960000).reshape(-1,32)
    assert digest(out/'draws.npz')==result['files']['draws']
    with np.load(out/'draws.npz') as f:
        for k,a in [('pos',pos),('ids',ids)]:
            assert sha256(a).hexdigest()==cfg['draws'][k]
            np.testing.assert_array_equal(a,f[k])
    return train,expected,rates,pos,ids


def trace(out,name,info,cfg,f263,starts,rates):
    for k,ext in [('weights','.pt'),('log','-updates.npz'),('raw','.npz')]:
        assert digest(out/(name+ext))==info[k]
    n = info['steps']
    assert n in (10000,30000) and 0<info['seconds']<=6300
    h = info['history']
    assert set(h)=={str(i) for i in (0,500,2000,5000,10000,20000,30000) if i<=n}
    assert h['0']==load(f263/'verified.json')['updates']['Mean']['history']['0']
    for scores in h.values():
        assert len(scores)==4 and all(0<=s['acc']<=1 and 0<=s['shuffle']<=1 for s in scores)
    stalled = max(h[k][1]['acc']-h[k][1]['shuffle'] for k in ('5000','10000'))<.1
    leaf = max(h[k][0]['acc'] for k in ('5000','10000'))<.8
    assert (n==10000)==(stalled or leaf)
    with np.load(out/(name+'-updates.npz')) as f:
        np.testing.assert_array_equal(f['starts'],starts[:n])
        np.testing.assert_array_equal(f['rates'],rates[:n])
        log = f['log']
    assert log.shape==(n,7) and np.isfinite(log).all()
    assert log[:,:6].min()>=0 and log[:,1].min()>0 and -.002<=log[:,6].min()<=log[:,6].max()<=2.002
    np.testing.assert_allclose(log[:,0],log[:,2:6].mean(1)+.5*log[:,6],rtol=1e-6,atol=1e-6)
    assert info['initial_loss']==log[0,0] and info['last100']==log[-100:].astype(float).mean(0).tolist()
    np.testing.assert_allclose(log[0,0],cfg['updates'][name]['loss'],rtol=1e-6,atol=1e-6)
    with np.load(f263/'Mean-updates.npz') as old:
        assert (abs(float(log[0,0])-float(old['log'][0,0]))<1e-5)==(name=='Freeze')


def exposure(train,starts,pos,ids,uniform):
    source = np.zeros(10000,dtype=int)
    actual = np.zeros_like(source)
    removed = np.zeros_like(actual)
    added = np.zeros_like(actual)
    positions = np.zeros(64,dtype=int)
    changed = 0
    starts,pos,ids = (x.reshape(-1) for x in (starts,pos,ids))
    for j in range(0,len(starts),16000):
        part = slice(j,j+16000)
        values = train[starts[part,None]+np.arange(64)]
        source += np.bincount(values.ravel(),minlength=10000)
        if uniform:
            slot = (np.arange(len(values)),pos[part])
            before = values[slot]
            added += np.bincount(ids[part],minlength=10000)
            removed += np.bincount(before,minlength=10000)
            positions += np.bincount(pos[part],minlength=64)
            values[slot] = ids[part]
            changed += int((values[slot]!=before).sum())
        actual += np.bincount(values.ravel(),minlength=10000)
    return dict(source=source,added=added,removed=removed,positions=positions,changed=changed,actual=actual)


def check_exposure(out,result,name,counts,sets):
    file = out/(name+'-exposure.npz')
    assert digest(file)==result['files'][name]
    with np.load(file) as original:
        assert set(original)==set(counts)
        for k,v in counts.items():
            np.testing.assert_array_equal(original[k],v)
    a = counts['added']
    summary = dict(changed=counts['changed'],replacements=int(a.sum()),minimum_added=int(a.min()),
                   maximum_added=int(a.max()),by_type={})
    for k,ix in sets.items():
        x = np.sort(counts['actual'][ix])
        middle = (x[len(ix)//2]+x[(len(ix)-1)//2])/2
        summary['by_type'][k] = dict(ids=len(ix),min=x[0],median=middle,max=x[-1],total=x.sum(),
                                      absent=np.count_nonzero(x==0))
    assert summary==result['exposure'][name]


def legacy(p,data):
    truth = p['rows'].ravel()[p['offset']]
    out = {}
    for k,ids in audit292.bands(p).items():
        chosen = np.flatnonzero(np.isin(truth[:7808],ids))
        x = (data['legacy'][chosen]==truth[chosen]).astype(int)
        diff = x-(data['natural'][0,chosen]==truth[chosen])
        out[k] = dict(n=x.size,correct=int(x.sum()),accuracy=audit292.rate(x),
                      better=int((diff==1).sum()),worse=int((diff==-1).sum()))
    for token in [8281,9451]:
        out[str(token)] = int(((truth[7808:]==token)&(data['legacy'][7808:]==token)).sum())
    return out


def cross_card(cfg,p,banks,f292):
    truth = p['rows'].ravel()[p['offset']]
    for name,archive in [('F259','F259Mean'),('Reference','F263Mean')]:
        with np.load(f292/(archive+'.npz')) as f:
            src = dict(f)
        for mode in ('synthetic','leaf','root'):
            if mode=='root' and name=='F259':
                continue
            if mode=='synthetic':
                x,y = src['pred'],banks[name]['pred']
                targets = np.arange(10000)[:,None,None]
            else:
                level = 3 if mode=='root' else 0
                x,y = src['natural'][level],banks[name]['natural'][level]
                targets = truth
            changed = np.count_nonzero(x!=y)
            flip = np.count_nonzero((x==targets)^(y==targets))
            stats = dict(n=x.size,differences=changed,correctness_changes=flip,
                         choice=(x.size-changed)/x.size,correctness=(x.size-flip)/x.size)
            assert stats==cfg['card'][name][mode]
            assert stats['choice']>=.90 and stats['correctness']>=(.95 if mode=='root' else .98)


def counts(ids,before,after,groups):
    summary = {}
    for d in range(4):
        key = str(8*2**d)
        x = (before[d,0]==ids).astype(int).ravel()
        y = (after[d,0]==ids).astype(int).ravel()
        donor = (after[d,1]==ids).ravel()
        entry = summary[key] = {}
        def item(left,right):
            return dict(n=left.size,base=int(left.sum()),correct=int(right.sum()),
                        fixed=int((right>left).sum()),damaged=int((left>right).sum()))
        for label,seen in groups.items():
            include = np.isin(ids.ravel(),seen)
            entry[label] = dict(**item(x[include],y[include]),donor=int(donor[include].sum()))
        entry['spans'] = item(x.reshape(-1,int(key)).min(1),y.reshape(-1,int(key)).min(1))
    return summary


def decision(steps,ref,losses,natural,summary):
    ids = summary['64']['all']
    spans = summary['64']['spans']
    checks = dict(completed=steps==30000,losses=losses<=ref//5,natural=natural>=4978,
                  tokens=ids['correct']>=ids['base']-ids['n']//100,
                  exact=spans['correct']>=spans['base']-spans['n']//10,
                  donor=all(x['all']['correct']-x['all']['donor']>=(3*x['all']['n']+9)//10
                            for x in summary.values()))
    return dict(checks=checks,decision='negative' if False in checks.values() else 'success')


def review_examples(result,p,stream,f257,banks,answers):
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    for task in ('natural_leaf','report_root'):
        if task=='natural_leaf':
            addresses = p['requests'][:7808]
            predicted = {k:v['natural'][0,:7808] for k,v in banks.items()}
        else:
            addresses = (768*np.arange(2048)[:,None]+np.arange(64)).ravel()
            predicted = {k:v[3,0].ravel() for k,v in answers.items()}
        target = stream[addresses]
        for name in FITS:
            change = (predicted[name]==target).astype(int)-(predicted['Reference']==target)
            for kind,sign in [('rescue',1),('damage',-1)]:
                order = sorted(np.flatnonzero(change==sign),key=lambda j:int(addresses[j]))[:4]
                for row,j in zip(result['examples'][f'{task}_{name}_{kind}'],order,strict=True):
                    assert row['position']==addresses[j]
                    start = addresses[j]//8*8
                    assert row['context']==b''.join(pieces[x] for x in stream[start:start+8]).decode('utf8','backslashreplace')
                    assert row['ids']==dict(target=target[j],**{k:x[j] for k,x in predicted.items()})
                    for k,v in row['ids'].items():
                        assert row['text'][k]==pieces[v].decode('utf8','backslashreplace')


def main(out,f257,f259,f263,f292):
    result,cfg = bindings(out,f257,f259,f263,f292)
    with np.load(f292/'panel.npz') as f:
        p = dict(f)
    stream = audit292.source(p,f257)
    groups = audit292.bands(p)
    train,starts,rates,pos,ids = inputs(out,f257,f263,cfg,result)
    for arm in FITS:
        info = result['updates'][arm]
        trace(out,arm,info,cfg,f263,starts,rates)
        n = info['steps']
        check_exposure(out,result,arm,exposure(train,starts[:n],pos[:n],ids[:n],arm=='Uniform'),groups)
    banks,marks,tables,answers = {},{},{},{}
    paths = {'F259':f259/'Mean','Reference':f263/'Mean','Uniform':out/'Uniform','Freeze':out/'Freeze'}
    for name,path in paths.items():
        with np.load(out/(name+'-markers.npz')) as f:
            bank = banks[name] = dict(f)
        audit292.check_files(bank,0 if name=='F259' else 3)
        assert bank['legacy'].shape==(7830,) and bank['legacy'].dtype==np.uint16 and bank['legacy'].max()<10000
        row,marks[name] = audit292.recount(p,bank)
        arm = result['arms'][name]
        assert row==arm['markers'] and legacy(p,bank)==arm['legacy']
        hashes = result['streams'][name]
        assert len(hashes['natural'])==len(bank['natural'])
        assert all(len(bytes.fromhex(h))==32 for h in [hashes['probe'],*hashes['natural']])
        state = torch.load(path.with_suffix('.pt'),map_location='cpu',weights_only=True)
        assert all(torch.isfinite(x).all() for x in state.values())
        tables[name] = state['base.table.weight'][:10000].numpy()
        if name=='F259':
            assert hashes['natural'][0]==cfg['legacy']
            np.testing.assert_array_equal(bank['legacy'],bank['natural'][0])
            continue
        assert np.array_equal(tables[name],tables['F259'])==(name=='Freeze')
        audit292.check_pair(result['damage'][name],p,marks['F259'],marks[name],bank,tables['F259'],tables[name])
        with np.load(path.with_suffix('.npz')) as f:
            raw = dict(f)
        np.testing.assert_array_equal(raw['ids'],stream[768*np.arange(2048)[:,None]+np.arange(64)])
        assert audit263.measure(raw)==arm['report']
        audit263._edges(raw,arm['report']['descent'])
        audit263._recount(raw,arm['report']['levels'])
        answers[name] = raw['pred']
        report = counts(raw['ids'],answers['Reference'],answers[name],groups)
        assert report==arm['tokens']
        del raw
        if name=='Reference':
            baseline = set(result['damage'][name]['primary']['lost_ids'])
            assert len(baseline)==cfg['card']['losses'] and abs(len(baseline)-810)<=40
            assert arm['report']==load(f263/'verified.json')['arms']['Mean']
            continue
        missed = set(result['damage'][name]['primary']['lost_ids'])
        assert arm['change']==dict(prevented=len(baseline-missed),persistent=len(missed&baseline),
            new=len(missed-baseline),reduction=1-len(missed)/len(baseline))
        correct = int(marks[name][2][groups['primary']].sum())
        assert decision(result['updates'][name]['steps'],len(baseline),len(missed),correct,report)==result['judgments'][name]
    cross_card(cfg,p,banks,f292)
    review_examples(result,p,stream,f257,banks,answers)
    assert result['decision']==result['judgments']['Uniform']['decision']
    print('F296 verified both schedules, exposure counts, marker losses, legacy reads, reports and verdict',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6
    main(*map(Path,sys.argv[1:]))
