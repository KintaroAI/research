"""F479. Scale frozen F471 addresses on real training distractors."""
from pathlib import Path
import sys

import numpy as np

from subword_common import HERE, digest, load, observations, stream, write
import posting_budget as index
import posting_scores as scores

SPEC = HERE.parent/'tasks/00467-subword-budgetpost.json'
CORPUS = '3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b'
PANEL = '603450843fe9d1ce1fde00140fb8107af046e489cdd61e8248e26c45aa795c62'
MODULES = ('subword_budgetpost','posting_budget','posting_scores','test_subword_budgetpost',
           'audit479','subword_common','audit257')
START = 300000000
B = 1024
Q = 768
eq = np.testing.assert_array_equal


def inputs(f257, f471):
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    for folder, witness in [(f257,CORPUS),(f471,PANEL)]:
        assert digest(folder/'verified.json') == digest(folder/'scores.json') == witness
        assert load(folder/'verified.json')['setup'] == digest(folder/'setup.json')
    assert digest(f257/'train.bin') == load(f257/'verified.json')['splits']['train']['sha']
    assert digest(f471/'records.npz') == load(f471/'verified.json')['raw']
    with np.load(f471/'records.npz') as z:
        data = {k:z[k] for k in ('source','df','letters','loc','Rare8Tags','PresentRare8','MissingRare8')}
        data['query'] = z['text'][:,64:96].copy()
        eq(z['text'][:,:64],data['source'][data['loc']])
    eq(data['loc']//B,np.arange(2*Q)//Q)
    assert data['query'].shape == (2*Q,32)
    df = data['df']
    data['weights'] = np.log(65537/(1+df.astype('f8')))
    eq(index.tag(data['source'],df,data['letters']),data['Rare8Tags'])
    for bank in (0,1):
        ix = index.Index(data['Rare8Tags'][bank*B:(bank+1)*B],data['weights'],data['letters'])
        for i,text in enumerate(data['query']):
            ref = data['PresentRare8' if i//Q==bank else 'MissingRare8'][i]
            top,ids,work = ix.query(text,'Shortest',None)
            eq(top+B*bank,ref)
            for method in index.METHODS:
                again,reached,used = ix.query(text,method,None)
                eq(again,top)
                eq(reached,ids)
                assert used[:2]==work[:2]
    cfg = dict(spec_sha256=digest(SPEC), numpy=np.__version__, f257=CORPUS, f471=PANEL,
               code={key:digest(HERE/(key+'.py')) for key in MODULES})
    return data,cfg


def extra(train,bank,data):
    count = (len(train)-START)//64
    bounds = [START+64*(count*k//2) for k in range(3)]
    segment = train[bounds[bank]:bounds[bank+1]].reshape(-1,64)
    forbidden = {row.tobytes() for row in data['query']} | {row.tobytes() for row in data['source']}
    keep = []
    target = index.LENGTHS[-1]-B
    for pos,block in enumerate(segment):
        x = block.tobytes()
        if x not in forbidden and not any(x[i:i+64] in forbidden for i in range(0,66,2)):
            keep.append(pos)
            if len(keep)==target:
                break
    assert len(keep)==target
    return np.array(keep,dtype='<u4')*64+bounds[bank]


def dataset(train,data,out):
    rows = []
    for bank in (0,1):
        starts = extra(train,bank,data)
        original = data['Rare8Tags'][bank*B:bank*B+B]
        blocks = train[START:START+64*((len(train)-START)//64)].reshape(-1,64)
        tags = index.tag(blocks[(starts-START)//64],data['df'],data['letters'])
        out[f'start{bank}'] = starts
        rows.append(np.vstack((original,tags)))
    return rows


def search(available,data,n,out):
    modes = [('Full','Shortest',None)]
    modes.extend((m+str(f),m,(n-1).bit_length()*f) for f in index.FACTORS for m in index.METHODS)
    results = {name:(np.empty((4*Q,8),'<u4'),np.empty((4*Q,8),'<u4')) for name,_,_ in modes}
    metadata = []
    for bank in (0,1):
        key = f'n{n}b{bank}'
        rng = np.random.default_rng(479000+1000000*bank+n)
        order = np.arange(n) if n==B else rng.permutation(n)
        perm = np.argsort(order)[:B]
        tags = available[bank][order]
        ix = index.Index(tags,data['weights'],data['letters'])
        out[key+'Order'] = order.astype('<u4')
        out[key+'Tags'] = tags
        out[key+'Ptr'] = ix.ptr
        out[key+'Slots'] = ix.slots
        metadata.append(dict(repeats=n-len(np.unique(tags.view('V16'))),
                             address=tags.nbytes+ix.ptr.nbytes+ix.slots.nbytes,
                             ptr=ix.ptr.nbytes,slots=ix.slots.nbytes,tags=tags.nbytes,
                             scratch=ix.total.nbytes+ix.lookup.nbytes))
        for i,text in enumerate(data['query']):
            j = 2*Q*bank+i
            present = i//Q==bank
            answer = perm[data['loc'][i]%B] if present else n
            for name,method,cap in modes:
                top,reached,work = ix.query(text,method,cap)
                assert cap is None or work[0]<=cap
                assert work[1]<=work[0] and work[2]<=8*work[1]
                positions,counts = results[name]
                positions[j] = top
                counts[j] = work+[answer in reached,answer in top,present,answer==top[0]]
        assert not ix.total.any() and not ix.lookup.any()
        print(n, bank, metadata[-1], flush=True)
    for name,(top,work) in results.items():
        out[f'n{n}'+name+'Top'] = top
        out[f'n{n}'+name+'Work'] = work
    rows,indicators = scores.summarize(results)
    ci = scores.intervals(indicators)
    summary = dict(banks=metadata,rows=rows,intervals=ci,guards=scores.decide(rows,ci))
    print(n,{key:rows[key]['top8'] for key in rows},summary['guards'])
    return summary


def main(mode,out,f257,f471):
    out.mkdir(parents=True,exist_ok=True)
    data,cfg = inputs(f257,f471)
    from test_subword_budgetpost import fixtures
    fixtures()
    cfg['observations'] = observations(SPEC,dict(archives=(0,2), words=(0,2),original=(0,4),
                                                sparse=(0,4),guards=(0,4),bookkeeping=(0,4)))
    setup = out/'setup.json'
    if mode=='preflight':
        write(setup,cfg)
        print('F471 recovered. Reference lists match for all five traversals in both banks.')
        return
    assert load(setup)==cfg
    record = {k:data[k] for k in ('query','loc','weights','letters')}
    available = dataset(stream(f257,'train'),data,record)
    report = {str(n):search(available,data,n,record) for n in index.LENGTHS}
    raw = out/'records.npz'
    if mode=='run':
        with raw.open('xb') as f:
            np.savez(f,**record)
    else:
        with np.load(raw) as z:
            assert set(z.files)==set(record)
            for k,v in record.items():
                eq(z[k],v,strict=True)
    result = dict(sizes=report,seed=4791,shared=data['weights'].nbytes+data['letters'].nbytes,
                  setup=digest(setup),raw=digest(raw),decision=scores.verdict(report))
    write(out/('scores.json' if mode=='run' else 'verified.json'),result)
    print(result['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
