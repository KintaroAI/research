"""F234. Intervene on reads of pooled history, keeping weights fixed."""
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import audit234
from crossed_graph import digest,write
import fold_scatter as scatter
import forest_frontier as study

tree,fold,src,frozen,shift = study.tree,study.fold,study.src,study.frozen,study.shift
SPEC = frozen.HERE.parent/'tasks/00222-forest-window.json'
F228 = 'fb4411d088a10152a970659520d7613f72f4a3d54100bdbfd6c7c3866ff65489'
F230 = 'b39ab33e11def190b178b7fd32e654ec1157f955126cb549259f7fa403a45573'
ARMS = ('Recent','Window','Leaves')
original = tree.layout


def layout(n,arm):
    if arm not in ARMS:
        raise ValueError(arm)
    ids,width = original(n,'Recent')
    if arm=='Leaves':
        width[width>1] = 0
    if arm=='Window':
        for i in range(1,n+1):
            k = i.bit_length()
            ids[i-1,:k] = np.arange(i-k,i)
            width[i-1,:k] = 1
    return ids,width


@contextmanager
def policies():
    study.clear()
    with patch.object(tree,'layout',layout),study.front.readers():
        try:
            yield
        finally:
            study.clear()


def install(m,arm):
    if arm not in ARMS:
        return fold.install(m,arm)
    tree.install(m,'Recent')
    for block in m.layers:
        block.forest_arm = arm
    return m


def check_layout(n,arm):
    ids,width = layout(n,arm)
    base = np.cumsum([0]+[n>>i for i in range(n.bit_length()-1)])
    for i in range(1,n+1):
        groups = np.zeros(i,dtype=int)
        for idx,w in zip(ids[i-1],width[i-1]):
            if w:
                at = (idx-base[int(w).bit_length()-1])*w
                assert 0<=at<i and at+w<=i and np.all(groups[at:at+w]==0)
                groups[at:at+w] = w
        assert groups.tolist()==audit234.lengths(i,arm)
    return n


def bind(cache,archive,prior,base,scattered,forest):
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    meta = scatter.sources(cache,archive,prior,base)
    for loc,ref in [(scattered,F228),(forest,F230)]:
        assert digest(loc/'verified.json')==digest(loc/'scores.json')==ref
        assert digest(loc/'setup.json')==frozen.load(loc/'verified.json')['setup']
        old = frozen.load(loc/'setup.json')
        assert old['code']==frozen.sources(*old['code'])
        assert old['weights']==meta['weights'] and old['report']==meta['report']
        meta['code'].update(old['code'])
    setup = frozen.load(scattered/'setup.json')
    scatter.require(setup['observations'])
    assert shift.admitted(frozen.load(study.SPEC),old['observations'])
    meta.update(f228=F228,f230=F230,spec_sha256=digest(SPEC),stream=setup['stream'])
    meta['code'].update(frozen.sources('forest_window','audit234'))
    data = (cache/'report.bin').read_bytes()
    pilots = setup['pilot']
    px = scatter.pack(pilots,data,setup['selection']['shards'])
    assert sha256(px.numpy()).hexdigest()==setup['pilot_stream']
    report = np.frombuffer(data,dtype=np.uint8)[256*8192:288*8192+1]
    return (meta,scatter.fixtures(scattered,cache),(pilots,px),
            torch.tensor(report,dtype=torch.long,device='cuda'),
            frozen.load(scattered/'verified.json')['results'],
            frozen.load(forest/'verified.json')['results'])


def preflight(archive,cases,pilots,report,old,ref):
    facts = defaultdict(list)
    for arm in ARMS:
        facts['layout'].extend([0]*check_layout(62,arm))
    costs = {a:tree.work(8192,a) for a in ARMS}
    assert costs['Recent']['legal']==costs['Window']['legal']>costs['Leaves']['legal']
    assert len({c['rectangles'] for c in costs.values()})==1
    for s in shift.SEEDS:
        m = frozen.frozen(archive,int(s))
        scores = scatter.score(m,*cases)
        facts['dense'].extend(abs(scores-np.asarray(old[s]['Dense']['scores'])).ravel())
        facts['pairs'].extend(int(src.pairs(scores[k]).sum()) for k in shift.GAPS.values())
        for arm in ('Dense','Recent'):
            loss = src.text_score(install(m,arm),report,False)
            facts['text'].extend(abs(np.subtract(loss['windows'],ref[s][arm]['text']['windows'])))
        for arm in ARMS:
            install(m,arm)
            test = scatter.check_pilot(m,*pilots)
            for k in ('visible','future'):
                facts[k].append(test[k])
            delta = abs(scatter.score(m,*pilots)-scatter.score(m,*pilots,independent=True))
            facts['pilot'].extend(delta.ravel())
            with patch.object(fold,'direct_row',audit234.direct_row):
                for i in (36*128+13,8003):
                    facts['row'].extend(fold.late_checks(m,arm,report,i))
        print(s, facts['pairs'][-2:],flush=True)
    return shift.observations(frozen.load(SPEC),facts)


def status(r):
    # First mention spans, with a prediction made BEFORE each completion byte.
    span = len(r['pair'][0])
    assert span==len(r['pair'][1])
    first = range(r['first']//128,1+(r['first']+span-1)//128)
    query = range(r['target']-1,r['target']+span-1)
    def visible(a,i):
        n = max(0,i//128-4)
        layout = audit234.lengths(n,a)
        return [j>=n or layout[j]==1 for j in first]
    return dict(single_first=all(visible('Recent',query[0])),
                single=all(all(visible('Recent',i)) for i in query),
                pooled=any(not all(visible('Recent',i)) for i in query),
                outside=all(not any(visible('Window',i)) for i in query))


def analyze(rows,records):
    groups = {}
    tdraw = np.random.default_rng(234).integers(0,32,(5000,32))
    ndraw = np.random.default_rng(234).integers(0,128,(5000,128))
    for g,sl in shift.GAPS.items():
        categories = [status(r) for r in rows[sl]]
        groups[g] = {k:[i for i,r in enumerate(categories) if r[k]] for k in categories[0]}
        for a,r in records.items():
            raw = np.asarray(r['scores'])[sl]
            x = r[g] = shift.describe(raw,rows[sl])
            x['strata'] = {}
            for label,idx in groups[g].items():
                x['strata'][label] = (shift.describe(raw[idx],[rows[sl][i] for i in idx])
                                      if idx else dict(n=0,both=0))
            if a=='Recent':
                x['vs'] = {other:shift.paired(raw,np.asarray(z['scores'])[sl],ndraw)
                           for other,z in records.items()}
    focus = records['Recent']
    focus['gains'] = {b:fold.paired(records,b,'Recent',tdraw) for b in records}
    transfer = (focus['gains']['Dense']['gain']>=-.03 and
                all(5*focus[g]['both']>=4*records['Dense'][g]['both'] and
                    focus[g]['median']>0 for g in shift.GAPS))
    return groups,bool(transfer)


@torch.inference_mode()
def main(mode,out,cache,archive,*sources):
    if not __debug__:
        raise RuntimeError('Keep verification enabled')
    meta,cases,pilots,report,old,ref = bind(cache,archive,*sources)
    out.mkdir(exist_ok=True,parents=True)
    setup = out/'setup.json'
    if mode=='preflight':
        obs = preflight(archive,cases,pilots,report,old,ref)
        print(obs,flush=True)
        write(setup,dict(**meta,observations=obs))
        return
    assert mode in ('run','verify')
    check = frozen.load(setup)
    assert all(check[k]==v for k,v in meta.items())
    assert shift.admitted(frozen.load(SPEC),check['observations'])
    replay = mode=='verify'
    saved = frozen.load(out/'scores.json') if replay else None
    results = {}
    passed = True
    for s in shift.SEEDS:
        m = frozen.frozen(archive,int(s))
        rec = results[s] = {}
        for a in ('Dense','Fold128'):
            rec[a] = dict(scores=old[s][a]['scores'],text=ref[s][a]['text'])
        for a in ARMS:
            install(m,a)
            raw = scatter.score(m,*cases,independent=replay)
            loss = src.text_score(m,report,replay)
            if replay:
                previous = saved['results'][s][a]
                for k in ('windows','edge','bpb'):
                    np.testing.assert_allclose(loss[k],previous['text'][k],rtol=0,atol=1e-8)
                np.testing.assert_allclose(raw,previous['scores'],rtol=0,atol=1e-6)
                raw = np.array(previous['scores'])
                loss = previous['text']
            rec[a] = dict(text=loss,scores=raw.tolist())
            print(s,a,loss['bpb'],[int(src.pairs(raw[sl]).sum()) for sl in shift.GAPS.values()],flush=True)
        groups,ok = analyze(cases[0],rec)
        passed &= ok
    useful = {a:all(row['Recent']['gains'][a]['passed'] for row in results.values())
              for a in ('Window','Leaves')}
    data = dict(setup=digest(setup),results=results,groups=groups,useful=useful,
                costs={a:tree.work(8192,a) for a in ARMS},
                decision='success' if passed else 'negative')
    audit234.check(data)
    if replay:
        assert data==saved
    write(out/('verified.json' if replay else 'scores.json'),data)
    print(mode,data['decision'],useful)


if __name__=='__main__':
    with policies():
        main(sys.argv[1],*map(Path,sys.argv[2:]))
