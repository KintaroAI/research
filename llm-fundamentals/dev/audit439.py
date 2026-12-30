"""F439. Recreate rankings and decisions from physical slots and F432 archive keys."""
from pathlib import Path
import hashlib
import sys

import numpy as np

import audit386
import audit416
import audit426
from audit257 import digest, load
from audit329 import arrays

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00427-subword-timefold.json'
PIN = 'e730e13d73379a9243b2161324e4b6d319c60b6538504b172ebf6287fe2c6911'
ARMS = ('Wide','Back','Fold','Broken','Regroup')
N = 3840
eq = np.testing.assert_array_equal
near = audit386.near
unit = audit416.unit


def hashes(out,root):
    src = root/'exp_00432/001_neighbor'
    x = load(out/'verified.json')
    cfg = load(out/'setup.json')
    assert x == load(out/'scores.json') and x['setup'] == digest(out/'setup.json')
    assert x['elapsed'] == digest(out/'timings.json')
    assert cfg['f432'] == digest(src/'verified.json') == PIN
    assert cfg['spec_sha256'] == digest(SPEC)
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    assert cfg['rule'] == load(src/'setup.json')['rule']
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py')) == h
    for folder in (out,src):
        for name,h in load(folder/'verified.json')['raw'].items():
            assert digest(folder/(name+'.npz')) == h
    y,yes,no = audit386.assignment(arrays(src/'sources.npz'))
    return src,x,cfg['rule'],y.reshape(2,N),np.stack((yes,no))


def route(a,b):
    anchors = unit(a['anchors'])
    prior = unit(a['prior'])
    query = unit(a['query'])
    raw = anchors + prior
    damaged = anchors + np.roll(prior,-1,axis=0)
    eq(raw.astype('f2'),b['key'])
    eq(damaged.astype('f2'),b['shifted'])
    layouts = {}
    for vectors,record,k in ((anchors,a,'Wide'), (unit(b['key']),b,'Regroup')):
        placement = audit426.cpu_layout(vectors,5)
        eq(placement,record['layout'])
        eq(audit416.nodes(vectors,placement),record['summary'])
        path,visited = audit416.route(query,(placement,record['summary']),False,False)
        assert path.shape == (N,1022) and visited.shape == (N,192)
        assert np.diff(np.sort(visited),axis=1).min() > 0
        eq(visited,record['leaves' if k=='Wide' else 'opened'])
        layouts[k] = visited
        h = hashlib.sha256(np.ascontiguousarray(path)).hexdigest()
        for name in ARMS:
            if (name=='Regroup')==(k=='Regroup'):
                assert b[name+'-path'].item() == h
    leaves = {k:layouts['Regroup' if k=='Regroup' else 'Wide'] for k in ARMS}
    leaves['Back'] = leaves['Back'][:,:96]
    for name in ARMS:
        for i in range(0,N,32):
            r = slice(i,i+32)
            ids = np.sort(leaves[name][r])
            def dot(key):
                return (query[r,None] * key[ids]).sum(-1)
            def top(score):
                order = np.argsort(-score,axis=1,kind='stable')
                return np.take_along_axis(ids,order[:,:2],axis=1)
            if name in ('Fold','Regroup'):
                score = dot(b['key'])
                eq(top(dot(anchors)+dot(prior)),b[name+'-exact'][r])
            elif name == 'Broken':
                score = dot(b['shifted'])
            elif name == 'Back':
                score = dot(anchors)+dot(prior)
            else:
                score = dot(anchors)
            eq(top(score),b[name+'-final'][r])
    return leaves


def replay(out,src,tag,rule,target):
    ref = arrays(src/(tag+'-choice.npz'))
    base = arrays(src/(tag+'-read.npz'))
    choices = arrays(out/(tag+'-choice.npz'))
    text = arrays(out/(tag+'-read.npz'))
    leaves = route(ref,choices)
    recent = text['recent']
    eq(recent,base['recent'])
    table = dict(recent=recent.mean(1))
    for name in ARMS:
        k = name+'-'
        ranking,features = audit386.price_inputs(choices[k+'observed'],choices[k+'reference'])
        eq(ranking,choices[k+'rank'])
        near(features,choices[k+'features'])
        value = audit386.apply(features,rule)
        near(value,choices[k+'score'])
        accepted = value > rule['threshold']
        eq(accepted,choices[k+'accepted'])
        origin = choices[k+'final'][np.arange(N),ranking]
        eq(origin,choices[k+'winner'])
        if name in ('Wide','Back'):
            for label in ('winner','final','observed','reference','accepted'):
                eq(choices[k+label],ref[k+label])
            for label in ('full','mix'):
                eq(text[k+label],base[k+label])
        good = origin == target
        full = text[k+'full']
        eq(full[good],base['located'][good])
        w = np.where(accepted,.75,.0625)[:,None]
        cost = -np.logaddexp2(np.log2(w)-np.cumsum(full,axis=1),
                              np.log2(1-w)-np.cumsum(recent,axis=1))
        near(np.diff(cost,axis=1,prepend=0),text[k+'mix'])
        table[name] = (recent.sum(1)-cost[:,-1])/32
        table[k+'won'] = good
        table[k+'covered'] = (choices[k+'final'] == target[:,None]).any(1)
        table[k+'accepted'] = accepted
        table[k+'reached'] = (leaves[name] == target[:,None]).any(1)
        if name in ('Fold','Regroup'):
            table[k+'round'] = (choices[k+'exact']!=choices[k+'final']).any(1)
    print('Checked both layouts, ranks, decisions and text scores',tag,flush=True)
    return table


def paired(result,table):
    for j,label in enumerate(('present','missing')):
        for gap,row in result['views'][label].items():
            for name,expected in row.items():
                values = table[name][:,j]
                if gap != 'all':
                    values = values[int(gap)//32]
                near(expected,values.sum() if values.dtype==bool else values.mean())
    draw = np.random.default_rng(4391).integers(N,size=(5000,N))
    def estimate(x):
        trials = np.concatenate([x[d].mean(1) for d in np.split(draw,20)])
        return [x.mean(), *np.percentile(trials,[2.5,97.5])]
    for label,summary in result['effects'].items():
        a,b = label.split('-')
        diff = table[a] - table.get(b,0.)
        near(estimate(diff[:,0].mean(0)),summary['present'])
        near(estimate(diff[:,1].mean(0)),summary['missing'])
        if b == 'Recent':
            continue
        for label in ('won','covered'):
            left,right = [table[k+'-'+label][:,0] for k in (a,b)]
            eq((left & ~right).sum(1),summary[label]['gained'])
            eq((right & ~left).sum(1),summary[label]['lost'])
            if label == 'covered':
                for j,gap in enumerate((0,32)):
                    near(estimate(left[j].astype(int)-right[j]),summary['coverage'+str(gap)])


def check_cost(out,x):
    clocks = load(out/'timings.json')
    assert len(clocks) == 4
    for name in ARMS:
        n = 24576
        expected = dict(text=n*128*2,keys=n*128*2,nodes=(2*n//3-2)*128*2,address=n*4,
                        extra=n*128*2 if name=='Back' else 0)
        expected.update(total=sum(expected.values()),positions=920+127+255,
                        comparisons=1022+(2*96 if name=='Back' else 192))
        assert expected == x['costs'][name]
        build = ['anchor','material','regroup' if name=='Regroup' else 'base']
        if name!='Wide':
            build.append('previous')
        if name in ('Fold','Broken','Regroup'):
            build.append('shift' if name=='Broken' else 'sum')
        cost = sum(t[k] for t in clocks for k in build)
        end = cost+sum(sum(t[name].values())+t['recent']+t['query'] for t in clocks)
        near(x['timing'][name]['build'],cost)
        near(x['timing'][name]['total'],end)


def verdict(x):
    for method, outcome in [('Fold','decision'),('Regroup','secondary')]:
        effects = {k.split('-')[1]:v for k,v in x['effects'].items() if k.startswith(method+'-')}
        primary = method=='Fold'
        better = effects['Wide' if primary else 'Fold']['present']
        ok = better[0] >= .001
        certain = better[1] > 0
        if primary:
            ok &= effects['Broken']['present'][0] > 0 and effects['Back']['present'][0] > -.001
            certain &= effects['Broken']['present'][1] > 0 and effects['Back']['present'][1] > -.001
        for alt in (('Recent','Wide','Back') if primary else ('Recent','Fold')):
            ok &= effects[alt]['missing'][0] > -.001
            certain &= effects[alt]['missing'][1] > -.001
        for k in ('coverage0','coverage32'):
            coverage = effects['Back' if primary else 'Fold'][k]
            ok &= coverage[0] >= -.01
            certain &= coverage[1] >= -.01
        expected = 'negative' if not ok else 'success' if certain else 'inconclusive'
        assert x[outcome] == expected


def main(out,root):
    src,x,rule,y,ix = hashes(out,root)
    rows = [replay(out,src,f'g{g}-b{b}',rule,y[b]) for g in (0,32) for b in range(2)]
    table = arrays(out/'table.npz')
    assert set(rows[0]) == set(table)
    for key in table:
        stacked = np.stack([d[key] for d in rows]).reshape(2,2*N)
        near(stacked[:,ix],table[key])
    paired(x,table)
    check_cost(out,x)
    verdict(x)
    print('Costs, bootstrap intervals and decisions match',x['decision'],x['secondary'],flush=True)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv)==3
    main(*map(Path,sys.argv[1:]))
