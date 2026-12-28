"""F129. Audit actual tensor shares, each inherited value and all costs and gates."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

import verify_choose_style as smaller
import verify_rolling_loss as full
from verify_rolling_loss import (past, teach, read, load, archive, fingerprint, sample, Model,
                                 losses, identical, ORDERS, END, MIX)

ARMS=('Interface','Late')
STREAMS=('Early','Late','Fresh')
DATA='548939f540389ec9fb44a844cfb3f6c2ad6b5bce9186f4ec8ecd71202ab576b7'
RESULT='36e03e44c39f30728e70a33be7946b9be3fd114faa8042c20959e1c85029f492'


def same(a,b,key):
    identical(a.numpy(),b.numpy(),key)


def inheritance(split,partial,current,previous,arm):
    """Expected private values come from two different original checkpoints."""
    active=smaller.names(arm)
    assert set(partial)=={'weights','moments','step'} and partial['step']==previous['step']
    assert list(partial['weights'])==list(partial['moments'])==active
    for j,origin in enumerate((current,previous)):
        path=split[j]
        assert path['step']==origin['step']
        old=dict(zip(origin['model'],origin['opt']['state'].values(),strict=True))
        for k,p in path['model'].items():
            expected=(origin if k in active else current)['model'][k]
            same(p,expected,(j,k))
        for name,state in zip(active,path['opt']['state'].values(),strict=True):
            if j:
                same(partial['weights'][name],origin['model'][name],name)
                assert set(partial['moments'][name])==set(state)
            for part in state:
                same(state[part],old[name][part],(j,name,part))
                if j:
                    same(partial['moments'][name][part],old[name][part],part)


def chronology(start,stamps,t,writes,held):
    for j in range(2):
        last=t
        for n,rec in sorted(stamps.items()):
            if n<=t:
                continue
            first=start if last==t else stamps[last]
            changes=int(np.count_nonzero(writes[last:n]==j))
            assert rec['steps'][j]==first['steps'][j]+changes
            for k in ('models','optimizers'):
                assert (first[k][j]!=rec[k][j])==bool(changes)
            if not changes and last in held:
                identical(held[last][:,:,j],held[n][:,:,j],(last,n,'idle'))
            last=n


def audit(prior,root,o,name,arm,data,versions):
    directory=root/o/name/arm
    old=prior/o/name/'Rolling'
    mark=read(directory/'state.json')
    assert (o,name,arm)==(mark['order'],mark['name'],mark['arm'])
    versions.add((mark['source'],mark['torch']))
    assert mark['keys']==smaller.names(arm)
    values=archive(directory/'trace.npz')
    raw,writes=values['online'],values['updates']
    t,_,checks,copies=full.trace('Rolling',values)
    previous,reference=full.manifest(old,o,name,'Rolling')
    assert t==previous['trigger']==mark['trigger']
    assert mark['copies']==len(copies) and copies[-1]==full.backup(t)
    assert checks==previous['checks']
    # The common moving path remains identical through the first post-alarm prediction.
    with np.load(old/'trace.npz') as z:
        identical(raw[:t+1,:,0],z['online'][:t+1,:,0],'common prefix and deciding forecast')
    current,=load(old/'moving.pt')
    backup,=load(old/'saved.pt')
    assert reference['saved.pt']==previous['copies'][str(copies[-1])]
    split=load(directory/'split.pt')
    opened,counts=smaller.snapshot(split,arm)
    assert opened==mark['fingerprints']['split'] and counts==mark['counts']
    inheritance(split,load(directory/'partial.pt'),current,backup,arm)
    net=Model(200,0).double().eval()
    for j,child in enumerate(split):
        net.load_state_dict(child['model'])
        sample(net,data[name][t:t+1],raw[t:t+1,:,j],f'first prediction {j}')
    times=full.points(name)
    assert {p.name for p in directory.glob('*.pt')}=={'partial.pt','split.pt',*(f'{n:05}.pt' for n in times)}
    assert set(mark['fingerprints'])=={'split',*map(str,times)}
    held,stamps,probes={},{},{}
    regions=dict(story=np.arange(506),play=np.arange(506,1012))
    for n in times:
        pair=n>=t
        path=f'{n:05}.pt'
        state=load(directory/path)
        held[n]=losses(np.load(directory/f'test_{n:05}.npy'),(1012,128,1+int(pair)))
        if not pair:
            stamps[n]=fingerprint(state)
            assert stamps[n]==reference[path]
            identical(held[n],np.load(old/f'test_{n:05}.npy'),f'common tests {n}')
        else:
            stamps[n],sizes=smaller.snapshot(state,arm)
            assert sizes==counts and stamps[n]['fixed']==opened['fixed']
        assert stamps[n]==mark['fingerprints'][str(n)]
        probes[str(n)]=past.evaluate(held[n],regions,0 if pair else None)
    chronology(opened,stamps,t,writes,held)
    full.samples(directory,None,raw,data[name],data['tests'],held)
    flags=data['fresh_labels' if name=='Fresh' else 'shakespeare']
    live=past.evaluate(raw,full.periods(name,flags),t,writes)
    cost=past.charge(t,np.zeros(END,bool),copies,writes,full.SIZE)
    assert cost['targets']==np.count_nonzero(raw>=0)
    p=smaller.PRIVATE[arm]
    cost.update(weights=smaller.W+p,served_bytes=4*(smaller.W+5*p),
                workspace_bytes=full.SIZE+12*p,checks=t-287)
    print(o,name,arm,'trigger',t,'verified stores, moments, partial snapshot and clocks',flush=True)
    return dict(trigger=t,online=live,probes=probes,cost=cost)


def verdict(a,baselines,offset,quiet):
    ref=baselines['Rolling']
    prior=full.decisions(dict(baselines,Rolling=a),quiet,offset)['Rolling']
    diffs={}
    passed=True
    for i in ('mix','return','play','story'):
        u,b=a['online'][i]['pair'],ref['online'][i]['pair']
        diffs[i]=u-b
        passed &= u<=b+.03
    for n in map(str,(offset+8192,16384)):
        for i in ('play','story'):
            u,b=a['probes'][n][i]['pair'],ref['probes'][n][i]['pair']
            diffs[i+n]=u-b
            passed &= u<=b+.03
    storage=max(a['cost'][i]/ref['cost'][i] for i in ('served_bytes','workspace_bytes','weights'))<=.85
    tests=dict(prior,rolling=passed,storage=storage,passed=prior['passed'] and prior['saved'] and storage and passed)
    return dict(tests=tests,gaps=diffs,worst=max(diffs.values()))


def verify(prior,root):
    assert sha256((prior/'data.json').read_bytes()).hexdigest()==DATA
    assert sha256((prior/'summary.json').read_bytes()).hexdigest()==RESULT
    data=archive(prior/'data.npz')
    assert {k:full.digest(v) for k,v in data.items()}==read(prior/'data.json')['sha256']
    ref=read(prior/'summary.json')
    versions,cases=set(),{}
    for o in ORDERS:
        for name in STREAMS:
            key=o+'/'+name
            observed={k:audit(prior,root,o,name,k,data,versions) for k in ARMS}
            controls=ref['cases'][key]['arms']
            for a in controls.values():
                a['cost']['weights']=a['cost']['served_bytes']//12
            quiet=ref['plain'][o]['Control' if name=='Fresh' else 'Plain']
            off=full.OFFSETS[name]
            results={k:verdict(observed[k],controls,off,quiet) for k in ARMS}
            cases[key]=dict(offset=off,arms=dict(controls,**observed),gates=results)
    assert len(versions)==1
    passed=[k for k in ARMS if all(x['gates'][k]['tests']['passed'] for x in cases.values())]
    result=read(root/'summary.json')
    teach.progress.exact_fields(result,dict(cases=cases,passing=passed),'F129')
    assert (root/'comparison.html').read_text().count(json.dumps(result,allow_nan=False))==1
    print('Verified scores, costs, cases and viewer. Passing',passed)


def compare(a,b):
    assert a.resolve()!=b.resolve()
    for p in a.glob('*/*/*/state.json'):
        x,y=p.parent,b/p.parent.relative_to(a)
        assert p.read_bytes()==(y/p.name).read_bytes()
        past.same_archive(x/'trace.npz',y/'trace.npz',('online','updates'))
        for test in x.glob('*.npy'):
            identical(np.load(test),np.load(y/test.name),test.name)
        # Both full audits have already matched every real checkpoint with this manifest.
        assert set(q.name for q in x.iterdir())==set(q.name for q in y.iterdir())
    assert len(list(a.glob('*/*/*/state.json')))==len(list(b.glob('*/*/*/state.json')))==12
    for k in ('summary.json','comparison.html'):
        assert (a/k).read_bytes()==(b/k).read_bytes()
    print('All twelve runs reproduced exact arrays, verified logical states, scores and viewer.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Require assertions')
    torch.set_num_threads(1)
    if sys.argv[1]=='--compare':
        compare(*map(Path,sys.argv[2:]))
    else:
        verify(*map(Path,sys.argv[1:]))
