"""Independent CPU audit for F110. Read only trial inputs and the replay archive."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

STEPS = (64,256,1024,4096,16384,65536)
F109 = '15e882329f6177aaa085458c51a1047284280d72ef2c3c25f4cd1fe704b0fcdd'
F102 = {'SG':'c9a41916d50846eb5aeb5191a7fb5ecf7b0f324c3d3b4c99f7f4b85f4c38279b',
        'GS':'3d4903fb7d731292b05af13e1b6b79289a93e30d512bfe9c30924152e9418301'}
NAMES = ('Original','Current','Most','Least','All')
SIZES = dict(S=512,Sio=512,G=512,Gio=512,**{'end-S':256,'end-G':256},H=512)
RULES = ('Free','Table')
LOG2 = math.log(2)


def digest(data):
    return sha256(data).hexdigest()


def close(x,y):
    assert abs(x-y)<1e-11, (x,y)


def selector(fixed,folder,train,test,reported):
    """Calculate letter losses from the published F102 tables one transition at a time."""
    path = fixed/(folder.name+'.npz')
    assert digest(path.read_bytes()) == F102[folder.name]
    with np.load(path) as f:
        bi, tri = f['bi'], f['tri']
        limit = f['cutoffs'][0,0]
    assert reported['cutoff'] == limit
    assert bi.nbytes+tri.nbytes == 326592
    ids = {c:i for i,c in enumerate(b' abcdefghijklmnopqrstuvwxyz')}

    def compute(row):
        x = [ids[c] for c in row[:33].tobytes()]
        return [math.fsum([bi[x[0],x[1],j]] + [tri[a,b,c,j]
                 for a,b,c in zip(x,x[1:],x[2:])])/32 for j in range(2)]

    with np.load(folder/'table.npz') as table:
        assert digest(table['test'].tobytes()) == reported['selector']
        for k,rows in [('train',train[:64]), ('test',test)]:
            scores = [compute(row) for row in rows]
            np.testing.assert_allclose(scores,table[k][:len(rows)],atol=1e-11,rtol=0)
            yield [tuple(range(4)) if abs(s-g) <= limit else
                   ((0,1) if s < g else (2,3)) for s,g in scores]


def first_updates(folder,arm,pairs,reported):
    path = folder/'00064'
    with np.load(path/(arm+'.npz')) as f:
        costs = f['prefix']
        winners = f['winner']
    assert costs.shape == (64,4,32)
    assert digest(winners.tobytes()) == reported['winners']
    counts = [0]*4
    for idx,raw in enumerate(costs):
        active = pairs[idx] if arm == 'Table' else range(4)
        for i,line in enumerate(raw):
            if i in active:
                assert np.isfinite(line).all() and line.min() >= 0
            else:
                assert np.isposinf(line).all()
        who = min(active,key=lambda j:math.fsum(raw[j]))
        assert winners[idx] == who
        counts[who] += 1
    state = json.loads((path/'state.json').read_text())['arms'][arm]
    assert counts == state['counts']
    top, low = counts.index(max(counts)), counts.index(min(counts))
    assert reported['practice'] == dict(counts=counts, Most=top, Least=low)
    return top,low


def read_loss(folder,step,arm,inputs):
    path = folder/f'{step:05}'
    raw = np.load(path/(arm+'-test.npy'))
    assert raw.shape == (3072,128,4) and raw.dtype == np.float32
    assert np.isfinite(raw).all() and raw.min()>=0
    assert digest(raw.tobytes()) == inputs['arms'][arm]['probes'][str(step)]
    info = json.loads((path/'state.json').read_text())
    assert info['end']==step and info['provenance']['order']==folder.name
    assert info['provenance']['seed']==2701 and info['provenance']['cutoff']==inputs['cutoff']
    values = raw.transpose(0,2,1).astype(float)
    pre = values[:,:,:32].sum(2)
    post = values[:,:,32:].sum(2)/(96*LOG2)
    return pre, post


def replay(old,new,pairs,top,low):
    """Choose each original winner first, then compare its loss with each challenger."""
    old_prefix, old_suffix = old
    new_prefix, new_suffix = new
    chosen, costs = [], []
    for a,b,candidates in zip(old_prefix,new_prefix,pairs,strict=True):
        start = min(candidates,key=a.__getitem__)
        current = min(candidates,key=b.__getitem__)
        best = min(range(4),key=b.__getitem__)
        invited = [4+j if b[j]<a[start] else start for j in (top,low,best)]
        chosen.append([start,current+4,*invited])
        n = len(candidates)
        costs.append([n,n,n+1,n+1,n+4])
    ids = np.asarray(chosen,dtype=np.uint8).T
    vals = np.empty(ids.shape)
    for i,row in enumerate(ids):
        for j,w in enumerate(row.tolist()):
            vals[i,j] = new_suffix[j,w-4] if w>=4 else old_suffix[j,w]
    return ids, np.asarray(costs).T, vals


def groups():
    start = 0
    for key,size in SIZES.items():
        yield key,slice(start,start+size)
        start += size


def inspect(point,raw,top,low,saved,control):
    ids,costs,values = raw
    np.testing.assert_array_equal(saved,ids,strict=True)
    results = {}
    for i,key in enumerate(NAMES):
        result = point['methods'][key]
        assert result['prefixes'] == sum(costs[i].tolist())
        assert result['forward_targets'] == result['prefixes']*32 + 3072*128
        change = {}
        for name,s in groups():
            r = result['groups'][name]
            picks = ids[i,s]
            base = values[0,s]
            losses = values[i,s]
            change[name] = float(losses.mean()-base.mean())
            close(r['loss'],math.fsum(losses)/SIZES[name])
            close(r['delta'],change[name])
            close(r['vs_current'],losses.mean()-values[1,s].mean())
            close(r['candidates'],costs[i,s].mean())
            assert r['selected'] == [int(sum(picks == j)) for j in range(8)]
            assert r['helped'] == sum(losses < base) and r['hurt'] == sum(losses > base)
            assert r['later'] == sum(picks>=4)
            assert r['switched'] == sum((picks & 3) != ids[0,s])
            if i<2 and control:
                close(r['loss'],control[i][name]['bpc'])
                assert np.bincount(picks & 3,minlength=4).tolist() == control[i][name]['selected']
        gain = -change.pop('H')
        assert result['worst'] in change
        close(change[result['worst']],max(change.values()))
        checks = dict(acquired=gain >= .03,
                      near_current=values[i,-512:].mean() <= values[1,-512:].mean()+.03,
                      retained=max(change.values()) <= .03)
        assert checks == result['checks']
        results[key] = all(checks.values())
        assert result['passed'] == results[key]
    different = np.count_nonzero(ids[2,-512:] != ids[3,-512:])
    gap = values[2,-512:].mean()-values[3,-512:].mean()
    check = point['selection']
    close(gap,check['gap'])
    meaningful = bool(top != low and different)
    assert different == check['different_on_H'] and check['informative']==meaningful
    assert check['beats_least'] == (meaningful and gap<0)
    return results, meaningful, gap


def intact(folder,step,arm,table):
    # Extra replication check against F109's scorer if its write-up is still pending.
    from absence_score import probes
    masks = {k:np.ones((3072,4),bool) for k in RULES}
    for j,row in enumerate(table):
        masks['Table'][j] = [i in row for i in range(4)]
    raw = np.load(folder/f'{step:05}'/(arm+'-test.npy'))
    return probes(raw,masks,{})


def audit(fixed,base,out,until):
    assert digest((base/'data.json').read_bytes()) == F109
    meta = json.loads((base/'data.json').read_text())
    with np.load(base/'data.npz') as a:
        train,test = a['train'],a['test']
        assert all(digest(a[k].tobytes())==h for k,h in meta['hashes'].items())
    report = json.loads((out/'summary.json').read_text())
    with np.load(out/'choices.npz') as a:
        archive = {k:a[k] for k in a.files}
    assert set(archive)==set(report['cases']) and len(archive)==8
    assert report['steps']==[step for step in STEPS if step<=until]
    assert report['sizes']==SIZES and tuple(report['methods'])==NAMES
    assert report['table_bytes']==326592
    for name,n in zip(NAMES,(4,4,5,5,8)):
        assert report['storage'][name] == 4*562176*n
    path = base/'summary.json'
    reference = json.loads(path.read_text()) if path.exists() else None
    verdict = []
    for order in ('SG','GS'):
        inputs = report['inputs'][order]
        folder = base/order
        first, table = selector(fixed,folder,train,test,inputs)
        start = read_loss(folder,0,'Table',inputs)
        for train_rule in RULES:
            top,low = first_updates(folder,train_rule,first,inputs['arms'][train_rule])
            for x,y in zip(start,read_loss(folder,0,train_rule,inputs)):
                np.testing.assert_array_equal(x,y)
            if reference is None:
                old_control = intact(folder,0,train_rule,table)
            for i,step in enumerate(report['steps']):
                current = read_loss(folder,step,train_rule,inputs)
                if reference is None:
                    live_control = intact(folder,step,train_rule,table)
                for access in RULES:
                    pairs = table if access == 'Table' else [range(4)]*len(test)
                    key = '_'.join([order,train_rule,access])
                    point = report['cases'][key][str(step)]
                    if reference is not None:
                        known = reference[order]['points']
                        control = [known[str(t)]['test'][train_rule][access] for t in (0,step)]
                    else:
                        control = [old_control[access],live_control[access]]
                    raw = replay(start,current,pairs,top,low)
                    result = inspect(point,raw,top,low,archive[key][i],control)
                    if train_rule==access=='Table' and step==65536:
                        verdict.append(result)
        print(order,'verified',len(report['steps'])*4*5*3072,'frozen decisions, all probe splits and costs')
    if until == 65536:
        passed = {k:all(v[k] for v,_,_ in verdict) for k in NAMES}
        meaningful = all(flag for _,flag,_ in verdict)
        beats = meaningful and all(gap<0 for _,_,gap in verdict)
        assert report['decision'] == dict(passed=passed,informative=meaningful,
                                          beats_least=beats,credit_counts=beats and passed['Most'])
        print('Decision verified',report['decision'])
    else:
        assert 'decision' not in report
        print('Provisional audit only')
    print('Intact controls matched F109', 'summary' if reference else 'probe scorer')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fixed','base','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--until',type=int,choices=STEPS,default=65536)
    args = parser.parse_args()
    audit(args.fixed,args.base,args.out,args.until)
