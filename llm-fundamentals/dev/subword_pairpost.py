"""F481. Bounded pair posting lookup on F479's fixed open archives."""
from pathlib import Path
import sys

import numpy as np

import posting_budget as single
import pairpost_index as pair
import pairpost_score as score
import subword_budgetpost as previous
from subword_common import HERE,load,digest,observations,write,stream
from subword_countwords import store

PIN = '5a6740c66bd2ad42f0088ce478abd9cba81e29fac0798b6310720ff9e69227a5'
SPEC = HERE.parent/'tasks/00469-subword-pairpost.json'
CODE = sorted(set(previous.MODULES)|{'pairpost_index','pairpost_score','subword_pairpost',
                                     'test_subword_pairpost','subword_countwords','audit481'})
BASE = ('Full','Rescore32','Rescore128')
eq = np.testing.assert_array_equal


def inputs(corpus,original,archive):
    data,base = previous.inputs(corpus,original)
    assert digest(archive/'verified.json')==digest(archive/'scores.json')==PIN
    src = load(archive/'verified.json')
    assert digest(archive/'setup.json')==src['setup']
    assert digest(archive/'records.npz')==src['raw']
    old = load(archive/'setup.json')
    assert all(old[k]==v for k,v in base.items())
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg = dict(f479=PIN,f471=base['f471'],f257=base['f257'],numpy=np.__version__,
               spec_sha256=digest(SPEC),code={k:digest(HERE/(k+'.py')) for k in CODE})
    return data,cfg,src


def records(f,n,b):
    label = f'n{n}b{b}'
    tags = f[label+'Tags']
    order = f[label+'Order']
    ix = slice(1536*b,1536*(b+1))
    old = {name+k:f[f'n{n}'+name+k][ix] for k in ('Top','Work') for name in BASE}
    one = (f[label+'Ptr'],f[label+'Slots'])
    return tags,order,one,old


def answers(loc,order,b):
    n = len(order)
    ids = np.arange(n) if n==1024 else np.random.default_rng(479000+b*1000000+n).permutation(n)
    eq(ids,order)
    truth = np.where(loc//1024==b,np.argsort(order)[loc%1024],-1).astype('i4')
    assert len(np.unique(truth[truth>=0]))==768
    return truth


def restore(corpus,f,data):
    starts = {}
    archive = previous.dataset(stream(corpus,'train'),data,starts)
    for k,a in starts.items():
        eq(f[k],a,strict=True)
    for k in ('weights','letters','loc','query'):
        eq(f[k],data[k],strict=True)
    checks = 0
    for n in single.LENGTHS:
        for b in (0,1):
            tags,order,one,old = records(f,n,b)
            truth = answers(data['loc'],order,b)
            eq(tags,archive[b][order],strict=True)
            ix = single.Index(tags,data['weights'],data['letters'])
            eq(one[0],ix.ptr,strict=True)
            eq(one[1],ix.slots,strict=True)
            for i,q in enumerate(data['query']):
                for name,method,factor in [('Full','Shortest',0),('Rescore32','Rescore',32),
                                           ('Rescore128','Rescore',128)]:
                    cap = (n-1).bit_length()*factor if factor else None
                    top,seen,work = ix.query(q,method,cap)
                    y = truth[i]
                    eq(top,old[name+'Top'][i])
                    eq(work+[y in seen,y in top,y>=0,y==top[0]],old[name+'Work'][i])
                    checks += 1
        print('Matched F479 Full, Rescore32, Rescore128 and both support controls',n,flush=True)
    return checks


def run_bank(f,data,n,b,save):
    tags,order,one,old = records(f,n,b)
    pack = pair.build(tags)
    tag = f'n{n}b{b}'
    save(tag+'-pairs',pack)
    space = pair.footprint(tags,pack,one)
    policy = pair.Search(tags,data['weights'],data['letters'],pack,one)
    queries = data['query']
    result = {}
    for k in pair.METHODS:
        result[k+'Top'] = np.empty((len(queries),8),'u4')
        result[k+'Work'] = np.empty((len(queries),len(pair.FIELDS)),'u4')
        result[k+'Touched'] = np.zeros(len(queries),bool)
    # Keep only touched addresses needed to measure source eligibility later.
    reached = {k:[] for k in pair.METHODS}
    for i,q in enumerate(queries):
        packet = policy.probe(q)
        for k,factor in pair.METHODS.items():
            top,ids,work = policy.query(packet,k,policy.height*factor)
            result[k+'Top'][i] = top
            result[k+'Work'][i] = work
            reached[k].append(ids)
    assert not policy.lookup.any()
    y = answers(data['loc'],order,b)
    for k in pair.METHODS:
        result[k+'Touched'][:] = [wanted in ids for wanted,ids in zip(y,reached[k],strict=True)]
    shared = np.array([len(set(tags[j]).intersection(q)) if j>=0 else -1
                       for j,q in zip(y,queries,strict=True)],'i1')
    result.update(truth=y,shared=shared,**old)
    save(tag+'-rank',result)
    return result,space


def main(mode,out,corpus,panel,archive):
    data,cfg,src = inputs(corpus,panel,archive)
    setup = out/'setup.json'
    out.mkdir(parents=True,exist_ok=True)
    with np.load(archive/'records.npz') as f:
        if mode=='preflight':
            from test_subword_pairpost import fixtures
            fixtures()
            checks = restore(corpus,f,data)
            assert checks==36864
            cfg['observations'] = observations(SPEC,dict(archives=(0,3),support=(0,3072),
                   references=(0,checks),pairs=(0,4),damage=(0,2),counts=(0,4),margins=(0,4)))
            write(setup,cfg)
            print('Qualified F479 banks, ranked references, sparse probes and gates.')
            return
        old = load(setup)
        assert all(k['value']==0 for k in old.pop('observations')) and old==cfg
        raw,sizes = {},{}
        verify = mode=='verify'

        def save(tag,payload):
            raw[tag] = store(out,tag,payload,verify)[0]

        for n in single.LENGTHS:
            banks,meta = zip(*(run_bank(f,data,n,b,save) for b in range(2)),strict=True)
            metrics = score.assess(banks,meta)
            for k in BASE:
                row = src['sizes'][str(n)]['rows'][k]
                assert row['top8']==metrics['rows'][k]['hits']
            sizes[str(n)] = metrics
            print(n,{k:r['hits'] for k,r in metrics['rows'].items()},metrics['decision'],flush=True)
    report = dict(raw=raw,sizes=sizes,shared=src['shared'],setup=digest(setup),
                  decision=sizes['524288']['decision'])
    if verify:
        # Normalize tuples to their on-disk representation.
        for values in sizes.values():
            values['space'] = list(values['space'])
        assert report==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),report)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6 and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
