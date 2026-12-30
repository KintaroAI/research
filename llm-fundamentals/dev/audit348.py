"""F348. Independent source, paired geometry, decision, prediction and uncertainty checks."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import re
import sys

import numpy as np
from tokenizers import Tokenizer

from audit257 import load,digest
from audit311 import overlap
from audit325 import canonical,prior_rows,equal_summary,overlap_doc
from audit329 import arrays
import audit342
from audit333 import prior_rows_from_open
from story_corpus import BASE
from suffix_panel import VERIFIED
from recall_panel import F325
from wordindex_panel import F329,paths
from gap_panel import SPEC,HERE

eq=np.testing.assert_array_equal
FIXED=('First','Second','Third','Recent')


def qualify(out,data,cache):
    p=paths(data)
    prior_rows(data)
    cfg=load(p[257]/'setup.json')
    assert digest(cache/'manifest.json')==cfg['manifest']
    for name,h in cfg['artifacts'].items():
        assert digest(p[257]/name)==h
    for i,h in {**VERIFIED,325:F325,329:F329}.items():
        folder=p[i]
        assert digest(folder/'verified.json')==h
        result=load(folder/'verified.json')
        assert result==load(folder/'scores.json')
        assert digest(folder/'setup.json')==(result['training']['setup'] if i==258 else result['setup'])
        if i in (258,263,289):
            name,section={258:('terminal','training'),263:('Mean','updates'),289:('Both','training')}[i]
            item=result[section] if i==258 else result[section][name]
            assert digest(folder/(name+'.pt'))==item['weights']
        if i==301:
            assert digest(folder/'key-Both.npz')==result['raw']['key-Both']
        if i in (325,329):
            assert digest(folder/'source.json')==load(folder/'setup.json')['source']
            assert digest(folder/'rows.json')==load(folder/'source.json')['rows']
    f=p[257]
    assert digest(f/'train.bin')==load(f/'verified.json')['splits']['train']['sha']
    train=np.memmap(f/'train.bin',mode='r',dtype='<u2')
    meta=load(out/'source.json')
    assert digest(SPEC)==meta['spec'] and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for k,h in meta['code'].items():
        assert digest(HERE/(k+'.py'))==h
    assert digest(out/'rows.json')==meta['rows']
    assert digest(out/'panel.npz')==meta['panels']['source']
    rows=load(out/'rows.json')
    docs={r['doc'] for r in rows}
    assert len(docs)==len(rows)==8704
    assert docs.isdisjoint(prior_rows_from_open(p))
    selection=load(p[235]/'setup.json')['selection']
    source={**selection['shards'],**selection['excluded']}
    jobs=[(f'data{i:02d}.json',source[f'data{i:02d}.json'],docs) for i in (*range(42),49)]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        assert sum(pool.map(overlap_doc,jobs))==0
    print('Distinct source documents',len(docs),flush=True)
    tok=Tokenizer.from_file(str(f/'tokenizer.json'))
    pieces=[bytes.fromhex(x) for x in load(f/'pieces.json')]
    x=arrays(out/'panel.npz')
    assert set(x)=={'windows','arrival','trials'}
    spans=x['windows']
    assert spans.shape==(8704,224) and spans.dtype==np.dtype('<u2') and spans.max()<10000
    grouped=defaultdict(list)
    last=('',-1)
    for i,row in enumerate(rows):
        assert last<(row['shard'],row['index'])
        last=(row['shard'],row['index'])
        grouped[row['shard']].append((i,row))
    for name,items in grouped.items():
        assert 42<=int(name[4:6])<=45
        assert digest(BASE/name)==source[name]
        records=load(BASE/name)
        for i,row in items:
            story=records[row['index']]['story'].strip()
            assert canonical(story)==row['doc']
            ids=tok.encode(story,add_special_tokens=False).ids
            cut=row['offset']
            assert cut>0 and cut+224<len(ids)
            eq(spans[i],ids[cut:cut+224])
            # Verify disjoint byte intervals even for subwords splitting a character.
            edges=[0,cut,cut+32,cut+64,cut+96,cut+192,cut+224,len(ids)]
            parts=[b''.join(pieces[t] for t in ids[a:b]) for a,b in zip(edges,edges[1:])]
            assert all(parts) and b''.join(parts)==story.encode()
            assert re.search(rb'\n[\t\r ]*\n',b''.join(pieces[t] for t in spans[i])) is None
        del records
    headers=np.vstack([spans[:,32:96],spans[:,:64]])
    for part in (headers,spans[:,96:192].copy()):
        assert len(set(map(bytes,part)))==len(part) and not overlap(train,part).any()
    # The final 128-ID window includes the intact 96-ID query.
    for name,expected in (('Adjacent',headers[:8704]),('Gap32',headers[8704:])):
        f=out/name/'panel.npz'
        assert meta['panels'][name]==digest(f)
        panel=arrays(f)
        for key in ('arrival','trials'):
            eq(panel[key],x[key])
        eq(panel['windows'][:,:64],expected)
        eq(panel['windows'][:,64:],spans[:,96:])
    print('No complete 64-ID record, 96-ID query or query plus targets in training',flush=True)
    eq(x['arrival'].ravel(),np.random.default_rng(3482).permutation(8704))
    rng=np.random.default_rng(3483)
    eq(x['trials'][:512],rng.permutation(512))
    eq(x['trials'][512:],rng.permutation(8192)+512)
    for ix in (x['trials'][:512],x['trials'][512:]):
        eq(np.bincount(ix%4),np.full(4,len(ix)//4))
        assert not np.array_equal(ix%4,np.arange(len(ix))%4)
    return dict(stories=len(docs),pilots=512,report=8192,training=len(train))


def nested(out,labels,target):
    signals=arrays(out/'signals.npz')
    saved=arrays(out/'nested.npz')
    stats={}
    assert set(saved)=={'One','First32'}
    for k,width in [('One',1),('First32',32),('Likelihood',96)]:
        cost=signals['price'][:,:,:width].sum(-1)
        if k in saved:
            rank=np.array([min(range(4),key=lambda j:(row[j],tie[j]))
                           for row,tie in zip(cost,signals['tie'],strict=True)])
            eq(rank,saved[k])
        a=cost[np.arange(len(cost)),labels]
        b=np.stack([cost[np.arange(len(cost)),(labels+i)%4] for i in (1,2,3)])
        stats[k]=dict(wins=(a<b.min(0)).sum(),ties=(a==b.min(0)).sum(),
                      right=a.mean(),wrong=b.mean())
    equal_summary(target,stats)
    return saved


def paired(a,b,groups,labels):
    keys=('Trigram','Sign','Float','One','First32','Likelihood','Located','Recent')
    result={}
    for k in keys:
        left,lc=a[k]
        right,rc=b[k]
        delta=(left==labels).astype('f8')-(right==labels)
        result[k]=dict(lost=audit342.interval(delta,groups),
                       extra=audit342.interval((rc-lc).mean(1),groups))
    return result


def verify(out,p,table):
    for name,h in table['raw'].items():
        assert digest(out/(name+'.npz'))==h
    chosen,labels,groups=audit342.verify_actions(out,p)
    chosen.update(nested(out,labels,table['observed']))
    state=audit342.recount(out,chosen,labels,groups,table)
    chosen['Located']=labels
    costs=np.stack([arrays(out/('results-'+k+'.npz'))['cost'] for k in FIXED])
    rec={k:(address,costs[address,np.arange(len(address))]) for k,address in chosen.items()}
    print(out.name,'checked choices, readouts and decision',state,flush=True)
    return rec,labels,groups


def main(out,data,cache):
    cfg=load(out/'setup.json')
    result=load(out/'verified.json')
    assert result==load(out/'scores.json') and digest(out/'setup.json')==result['setup']
    assert cfg['source']==digest(out/'source.json') and cfg['spec_sha256']==digest(SPEC)
    for name,h in cfg['code'].items():
        assert digest(HERE/(name+'.py'))==h
    timing=load(out/'timings.json')
    plan=load(SPEC)
    for gate,row in zip(plan['input']+plan['control']+plan['measurement'],cfg['observations'],strict=True):
        assert gate['group']==row['group'] and gate['metric']==row['metric']=='errors'
        assert gate['op']=='==' and gate['limit']==row['value']==0 and row['count']>=gate['min_count']
    for name in ('Adjacent','Gap32'):
        pilot=cfg['pilot'][name]
        assert pilot['recent']-pilot['located']>=.02 and pilot['suffix']>pilot['located']
        assert min(timing[name].values())>0 and np.isfinite(list(timing[name].values())).all()
    assert cfg['qualification']==qualify(out,data,cache)
    p=paths(data)
    assert cfg['frozen']==load(p[325]/'setup.json')['frozen']
    a,left,g=verify(out/'Adjacent',p,result['conditions']['Adjacent'])
    b,right,h=verify(out/'Gap32',p,result['conditions']['Gap32'])
    eq(left,right)
    eq(g,h)
    suffix=arrays(out/'Adjacent/results-Suffix.npz')
    for k,v in arrays(out/'Gap32/results-Suffix.npz').items():
        eq(v,suffix[k])
    equal_summary(result['change'],paired(a,b,h,left))
    assert result['decision']==result['conditions']['Gap32']['decision']
    print('F348 verified paired effects and Gap32 decision',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    main(*map(Path,sys.argv[1:]))
