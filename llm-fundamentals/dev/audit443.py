"""F443. Recover long windows, candidate sets, mixtures and intervals independently on CPU."""
from pathlib import Path
import hashlib
import sys

import numpy as np
import tokenizers
import torch

import audit370
import audit386
import audit416
import audit426
from audit257 import digest, load
from audit329 import arrays
from story_corpus import BASE

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00431-subword-repfold.json'
PIN = 'e165133fe7da6caf8872aa1de537b5535065c740c63c613269e9150fb244203f'
eq = np.testing.assert_array_equal
near = audit386.near
ARMS = ('Wide','Fold','Regroup')


def validate(out,root):
    x,cfg = load(out/'verified.json'),load(out/'setup.json')
    assert x==load(out/'scores.json') and x['setup']==digest(out/'setup.json')
    assert cfg['spec_sha256']==digest(SPEC) and load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    ref = root/'exp_00439/001_timefold'
    assert cfg['f439']==digest(ref/'verified.json')==PIN
    assert cfg['rule']==load(ref/'setup.json')['rule']
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for k,h in x['raw'].items():
        assert digest(out/(k+'.npz'))==h
    for k in ('q','keys'):
        assert cfg['transfer'][k]['minimum']>=.9999
    for k in ('suffix','located'):
        assert cfg['transfer'][k]['mae']<=.01 and abs(cfg['transfer'][k]['mean'])<=.005
    assert x['cost']==dict(text=6291456,keys=6291456,nodes=4193792,address=98304,
                           extra=0,total=16875008,positions=1302,comparisons=1214)
    data = arrays(out/'sources.npz')
    p = root/'exp_00376/001_width'
    assert cfg['archive']['f376']==digest(p/'verified.json')
    eq(data['active'],arrays(p/'panel.npz')['active'][256:])
    rows = load(p/'rows.json')['active'][256:]
    eq(data['eligible'],np.array([r['offset']>64 for r in rows]))
    assert data['eligible'].sum()==1396
    raw = load(BASE/'data47.json')
    tok = tokenizers.Tokenizer.from_file(str(root/'exp_00257/001_corpus/tokenizer.json'))
    for j in np.flatnonzero(data['eligible']):
        item = rows[j]
        ids = tok.encode(raw[item['index']]['story'].strip(),add_special_tokens=False).ids
        begin = item['offset']-64
        eq(np.r_[data['before'][j],data['active'][j]],ids[begin:begin+352])
    for k,a in arrays(p/'bank.npz').items():
        eq(a,data[k])
    path = root/'exp_00370/001_offset/Random-4096.pt'
    state = torch.load(path,weights_only=True,map_location='cpu')
    return x,cfg['rule'],data,{k:v.numpy() for k,v in state.items()}


def source(data,gap,bank):
    full = np.column_stack((data['before'],data['active']))
    ix = np.arange(len(full))
    skip = np.full(len(ix),gap)
    asks = data['query'][bank]
    if gap==96:
        skip[~data['eligible']] = 32
        asks = asks[data['eligible'][asks]]
    start = 96-skip
    x = full[ix[:,None],start[:,None]+np.arange(128)]
    bank_ids = data['bank'][bank]
    positions = {k:i for i,k in enumerate(bank_ids)}
    target = np.array([positions.get(k,-1) for k in asks])
    return np.vstack([x,data['fill']])[bank_ids],full[asks,224:320],asks,target


def rank(packet,x,q,weights):
    anchor = audit370.compare_key(weights,x[:,64:],packet['anchor'])
    previous = audit370.compare_key(weights,x[:,:64],packet['prior'])
    query = audit370.compare_key(weights,q,packet['v'])
    eq((anchor+previous).astype('f2'),packet['key'])
    for regroup in (False,True):
        vectors = audit416.unit(packet['key']) if regroup else anchor
        layout = audit426.cpu_layout(vectors,5)
        summary = audit416.nodes(vectors,layout)
        eq(layout,packet['second' if regroup else 'layout'])
        eq(summary,packet['centers' if regroup else 'summary'])
        path,choices = audit416.route(query,(layout,summary),False,False)
        assert path.shape[1]==1022 and choices.shape[1]==192
        h = hashlib.sha256(np.ascontiguousarray(path)).hexdigest()
        for k in (('Regroup',) if regroup else ('Wide','Fold')):
            assert packet[k+'-path'].item()==h
            eq(choices,packet[k+'-visited'])
            for start in range(0,len(q),32):
                r = slice(start,start+32)
                ids = np.sort(choices[r])
                keys = anchor if k=='Wide' else packet['key']
                score = (query[r,None]*keys[ids]).sum(-1)
                ix = np.argsort(-score,axis=1,kind='stable')
                eq(np.take_along_axis(ids,ix[:,:2],axis=1),packet[k+'-final'][r])


def replay(out,gap,b,data,rule,model):
    tag = f'g{gap}-b{b}'
    routes = arrays(out/(tag+'-route.npz'))
    reads = arrays(out/(tag+'-read.npz'))
    x,q,asks,y = source(data,gap,b)
    rank(routes,x,q,model)
    recent,true = reads['recent'],reads['located']
    table = dict(asked=asks,source=y,recent=recent.mean(1),located=true.mean(1))
    for method in ARMS:
        k = method+'-'
        winner,features = audit386.price_inputs(routes[k+'observed'],routes[k+'reference'])
        eq(winner,routes[k+'rank'])
        near(features,routes[k+'features'])
        value = audit386.apply(features,rule)
        near(value,routes[k+'score'])
        choice = value > rule['threshold']
        eq(choice,routes[k+'accepted'])
        address = routes[k+'final'][np.arange(len(q)),winner]
        eq(address,routes[k+'winner'])
        table[k+'accepted'] = choice
        table[k+'reached'] = (routes[k+'visited']==y[:,None]).any(1)
        table[k+'covered'] = (routes[k+'final']==y[:,None]).any(1)
        good = table[k+'won'] = address==y
        full = reads[k+'full']
        eq(full[good],true[good])
        w = np.where(choice,.75,.0625)[:,None]
        cumulative = -np.logaddexp2(np.log2(w)-np.cumsum(full,axis=1),
                                    np.log2(1-w)-np.cumsum(recent,axis=1))
        near(np.diff(cumulative,prepend=0,axis=1),reads[k+'mix'])
        table[method] = (recent.sum(1)-cumulative[:,-1])/32
    print('Verified query assignment, directions, orders and costs',tag,flush=True)
    return table


def check(row):
    a,b,c = (row[k] for k in ('present','missing','vsRecent'))
    reach = list(row['coverage'].values())
    passed = a[0]>=.001 and min(b[0],c[0])>-.001 and min(t[0] for t in reach)>=-.01
    clear = a[1]>0 and min(b[1],c[1])>-.001 and min(t[1] for t in reach)>=-.01
    verdict = 'negative' if not passed else 'success' if clear else 'inconclusive'
    assert verdict==row['verdict']
    return verdict


def distributions(summary,tables,seed):
    n = tables[0]['asked'].shape[1]
    draw = np.random.default_rng(seed).integers(n,size=(5000,n))
    def interval(v):
        score = np.concatenate([v[batch].mean(1) for batch in np.split(draw,20)])
        return [v.mean(),*np.percentile(score,[2.5,97.5])]
    for label in ['pooled',*map(str,tables)]:
        part = summary['pooled'] if label=='pooled' else summary['gaps'][label]
        for i,side in enumerate(('present','missing')):
            scope = (0,32) if label=='pooled' else (int(label),)
            for k,s in part[side].items():
                if k=='trials':
                    assert s==n*len(scope)
                    continue
                v = np.concatenate([tables[g][k][i] for g in scope])
                near(v.sum() if v.dtype==bool else v.mean(),s)
    for comparison,row in summary['effects'].items():
        a,b = comparison.split('-')
        d = {g:t[a]-t[b] for g,t in tables.items()}
        for gap,t in tables.items():
            for field in ('won','covered','reached'):
                x,y = t[a+'-'+field][0],t[b+'-'+field][0]
                eq([(x & ~y).sum(),(~x & y).sum()],row['changes'][str(gap)][field])
                if field=='covered':
                    region = 'long' if gap==96 else 'short'
                    near(interval(x.astype(float)-y),row[region]['coverage'][str(gap)])
        for label,distances in [('short',[0,32]),('long',[96])]:
            if distances[0] not in tables:
                continue
            change = sum(d[k] for k in distances)/len(distances)
            gain = sum(tables[k][a][1] for k in distances)/len(distances)
            near(interval(change[0]),row[label]['present'])
            near(interval(change[1]),row[label]['missing'])
            near(interval(gain),row[label]['vsRecent'])
            check(row[label])
        if 96 in tables:
            near(interval(d[96][0] - (d[0][0]+d[32][0])/2),row['longer'])


def outcomes(x,tables,eligible):
    shorter = {g:tables[g] for g in (0,32)}
    subset = {g:{k:v[:,eligible] for k,v in table.items()} for g,table in shorter.items()}
    subset[96] = tables[96]
    distributions(x['all'],shorter,4431)
    distributions(x['eligible'],subset,4432)
    states = [check(x['all']['effects'][k]['short']) for k in ('Fold-Wide','Regroup-Fold')]
    assert x['decision']==('negative' if 'negative' in states else
                           'success' if states.count('success')==2 else 'inconclusive')
    assert x['secondary']==check(x['eligible']['effects']['Regroup-Wide']['long'])


def main(out,root):
    x,rule,data,model = validate(out,root)
    tables = {}
    for gap in (0,32,96):
        both = [replay(out,gap,b,data,rule,model) for b in range(2)]
        asker = np.r_[both[0]['asked'],both[1]['asked']]
        found = np.r_[both[0]['source'],both[1]['source']]>=0
        take = []
        for side in (True,False):
            ids = np.flatnonzero(found==side)
            take.append(ids[np.argsort(asker[ids])])
        stacked = tables[gap] = arrays(out/('table'+str(gap)+'.npz'))
        for k,r in stacked.items():
            near(r,np.r_[both[0][k],both[1][k]][np.stack(take)])
    outcomes(x,tables,data['eligible'])
    print('CPU matched coverage, costs, paired intervals and both decisions',
          x['decision'],x['secondary'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3
    main(*map(Path,sys.argv[1:]))
