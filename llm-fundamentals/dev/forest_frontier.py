"""F230. Score fixed hierarchical KV summaries in all layers on full prompts."""
from collections import defaultdict
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

import audit230
import fold_front as front
import forest_attention as tree
import prompt_shift as shift
from crossed_graph import digest, write

fold, src, frozen, names = front.old, front.src, front.frozen, front.names
SPEC = frozen.HERE.parent/'tasks/00218-forest-frontier.json'
F217 = '7c8748dcbff122e5232fbbd8c692a8eb63fc3132e7e28d7360bf9ac55ccb6c48'
F223 = '31bab9d2d723814967884abf3a1912a54a068260ea8438914f58cdc2521bff23'
ARMS = ('Dense','Fold128',*tree.TREES)
ROTATE = ARMS[2:]+ARMS[:2]
ORDERS = (ARMS, ARMS[::-1], ROTATE, ROTATE[::-1])


def bind(cache,archive,prior,recall,retry,late,early):
    assert frozen.load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    meta,_,_,_,cases,errors = shift.bind(cache,archive,prior,recall,retry)
    assert len(errors)==1024 and not any(errors)
    a,x = fold.historical(late,F217)
    b,y = fold.historical(early,F223)
    assert all(a[k]==v for k,v in meta.items())
    assert a['gpu']==b['gpu']=='NVIDIA GeForce RTX 4090'
    assert a['weights']==b['weights'] and a['report']==b['report']
    front.require(b['observations'])
    assert shift.admitted(frozen.load(shift.SPEC),a['observations'])
    report = frozen.inputs(cache,archive,'report')[256*8192:288*8192+1]
    code = {**a['code'],**b['code'],**frozen.sources('forest_attention','forest_frontier','audit230')}
    return (dict(code=code,spec_sha256=digest(SPEC),weights=b['weights'],early=F223,late=F217,
                 report=a['report'],gpu=a['gpu'],torch=a['torch'],stream=a['stream']),
            cases,torch.tensor(report,dtype=torch.long,device='cuda'),x['results'],y['records'])


def check_layout(n,arm):
    ids,width = tree.layout(n,arm)
    leaves = torch.arange(n*128,dtype=torch.float64).view(n,128,1)
    stored = torch.cat(tuple(tree.levels(leaves)))
    for j in range(n):
        widths = audit230.ranges(j+1,arm)
        assert width[j].tolist()==widths+[0]*(width.shape[1]-len(widths))
        assert sum(widths)==j+1
        offset = 0
        for index,w in zip(ids[j],widths):
            assert offset%w==0
            expected = leaves[offset:offset+w].reshape(128,w,1).mean(1)
            assert torch.equal(expected,stored[index])
            offset += w
    return n


def immutability(n):
    x = torch.randn((n,128,2),generator=torch.Generator().manual_seed(230))
    full = list(tree.levels(x))
    for i in range(1,n+1):
        yield max(float((z-r[:len(z)]).abs().max())
                  for z,r in zip(tree.levels(x[:i]),full))


def preflight(archive,cases,report,late,early):
    values = defaultdict(list)
    for arm in tree.TREES:
        values['layout'].extend([0]*check_layout(62,arm))
        work = tree.work(8192,arm)
        ref = fold.work(8192,'Fold128')['total']
        assert work['rectangles']==ref['rectangles']
        if arm!='Roots':
            assert work['legal']==ref['slots']
    values['change'].extend(immutability(62))
    rows,ids,_ = shift.pilots(*cases)
    x = ids.flatten(0,2).long().cuda()
    y = x.clone()
    y[:,6505:] = (y[:,6505:]+167)%256
    for s in shift.SEEDS:
        m = frozen.frozen(archive,int(s))
        raw = names.probe.score(m,*cases)
        values['dense'].extend(abs(raw-np.array(late[s]['Dense']['scores'])).ravel())
        values['pairs'].extend(int(src.pairs(raw[sl]).sum()) for sl in shift.GAPS.values())
        initial = m(x)[:,:256].clone()
        for arm in ('Dense','Fold128'):
            tree.install(m,arm)
            scores = src.text_score(m,report,False)
            values['text'].extend(abs(np.subtract(scores['windows'],early[s][arm]['text']['windows'])))
        for arm in tree.TREES:
            tree.install(m,arm)
            actual = m(x)
            diff = abs(actual-m(y))
            values['future'].append(float(diff[:,:6505].max()))
            values['visible'].append(float(diff[:,6505:].max()))
            values['common'].append(float(abs(actual[:,:256]-initial).max()))
            pilot = names.probe.score(m,rows,ids)
            values['pilot'].extend(abs(pilot-names.audit.log_scores(m,rows,ids.numpy(),False,'cuda')).ravel())
            with patch.object(fold,'direct_row',audit230.direct_row):
                for i in (36*128+13,8003):
                    values['row'].extend(fold.late_checks(m,arm,report,i))
        print('checked',s,values['pairs'][-2:], flush=True)
    return shift.observations(frozen.load(SPEC),values)


def benchmark(m,report):
    """Wall time includes the full model and every data-dependent preparation."""
    batches = report[:-1].view(32,8192).split(2)
    traces = []
    for order in ORDERS:
        round_data = []
        for arm in order:
            tree.install(m,arm)
            clear()
            warm = m(batches[0])
            assert warm.isfinite().all()
            del warm
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            resident = torch.cuda.memory_allocated()
            start = time.perf_counter()
            for x in batches:
                m(x)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            round_data.append(dict(arm=arm,seconds=elapsed,peak=torch.cuda.max_memory_allocated(),
                                   resident=resident))
        traces.append(round_data)
    clear()
    return dict(trials=traces,summary=fold.speed(traces))



def mention_width(r,arm,prior):
    """Number of tokens per vector at each byte of the first spelling."""
    n = max(0,r['target']//128-prior)
    if arm=='Dense' or not n:
        return [1]*len(r['pair'][0])
    if arm=='Fold128':
        widths = np.diff(front.boundaries(n,arm))
    else:
        widths = np.repeat(audit230.ranges(n,arm),128)
    end = widths.cumsum()
    return [int(widths[np.searchsorted(end,i,side='right')]) if i<n*128 else 1
            for i in range(r['first'],r['first']+len(r['pair'][0]))]


def clear():
    fold.geometry.cache_clear()
    tree.geometry.cache_clear()


def evaluate(m,arm,cases,report,previous):
    tree.install(m,arm)
    replay = previous is not None
    raw = shift.score(m,'Dense',*cases,independent=replay)
    loss = src.text_score(m,report,replay)
    if replay:
        for key in ('windows','edge','bpb'):
            np.testing.assert_allclose(previous['text'][key],loss[key],atol=1e-8,rtol=0)
        np.testing.assert_allclose(previous['scores'],raw,atol=1e-6,rtol=0)
        raw = np.array(previous['scores'])
        loss = previous['text']
    return dict(text=loss,scores=raw.tolist())


def analyze(records,rows):
    text_draws = np.random.default_rng(230).integers(0,32,(5000,32))
    names_draws = np.random.default_rng(230).integers(0,128,(5000,128))
    for arm,r in records.items():
        r['gains'] = {b:fold.paired(records,b,arm,text_draws) for b in ARMS}
        for gap,sl in shift.GAPS.items():
            raw = np.asarray(r['scores'])[sl]
            g = r[gap] = shift.describe(raw,rows[sl])
            g['vs'] = {b:shift.paired(raw,np.asarray(records[b]['scores'])[sl],names_draws)
                       for b in ('Dense','Fold128','Old','Roots')}
            g['singletons'] = {str(w):sum(max(mention_width(z,arm,w))==1 for z in rows[sl])
                               for w in (1,4)}
    return (records['Recent']['gains']['Fold128']['gain']>=-.005 and
            all(5*records['Recent'][g]['both']>=4*records['Dense'][g]['both']
                for g in shift.GAPS)),records['Recent']['gains']['Old']['passed']


@torch.inference_mode()
def main(mode,out,cache,archive,*sources):
    if not __debug__:
        raise RuntimeError('Keep checks enabled')
    meta,cases,report,late,early = bind(cache,archive,*sources)
    out.mkdir(exist_ok=True,parents=True)
    setup = out/'setup.json'
    if mode=='preflight':
        obs = preflight(archive,cases,report,late,early)
        print(obs,flush=True)
        write(setup,dict(**meta,observations=obs))
        return
    assert mode in ('run','verify')
    check = frozen.load(setup)
    assert all(check[k]==v for k,v in meta.items())
    assert shift.admitted(frozen.load(SPEC),check['observations'])
    replay = mode=='verify'
    saved = frozen.load(out/'scores.json') if replay else None
    results,timings = {},{}
    passed = placed = True
    for s in shift.SEEDS:
        m = frozen.frozen(archive,int(s))
        records = results[s] = {}
        for arm in ARMS:
            v = records[arm] = evaluate(m,arm,cases,report,saved['results'][s][arm] if replay else None)
            if arm=='Dense':
                np.testing.assert_allclose(v['scores'],late[s][arm]['scores'],atol=1e-6,rtol=0)
            if arm in ARMS[:2]:
                np.testing.assert_allclose(v['text']['windows'],early[s][arm]['text']['windows'],atol=1e-6,rtol=0)
            print(s,arm,v['text']['bpb'],[int(src.pairs(np.array(v['scores'])[sl]).sum())
                  for sl in shift.GAPS.values()],flush=True)
        success,placement = analyze(records,cases[0])
        passed &= success
        placed &= placement
        if replay:
            clock = saved['timings'][s]
            assert clock['summary']==fold.speed(clock['trials'])
        else:
            clock = benchmark(m,report)
        timings[s] = clock
        del m
    costs = {a:tree.work(8192,a) for a in tree.TREES}
    costs['Fold128'] = fold.work(8192,'Fold128')['total']
    data = dict(setup=digest(setup),results=results,timings=timings,costs=costs,
                decision='success' if passed else 'negative',placement=bool(placed))
    audit230.check(data)
    if replay:
        assert data==saved
    write(out/('verified.json' if replay else 'scores.json'),data)
    print(mode,data['decision'],data['placement'],flush=True)


if __name__=='__main__':
    with shift.capacity(8192),front.readers(),patch.object(fold,'ORDERS',ORDERS):
        main(sys.argv[1],*map(Path,sys.argv[2:]))
