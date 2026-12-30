"""F231. Continue two F157 models with matched full or Fold128 attention."""
from collections import defaultdict
import gc
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

import audit217
import audit231
from crossed_graph import digest, write
import fold_scatter as scatter
import fold_train as train
import prompt_shift as shift
import story_corpus

front, frozen, fold = scatter.front, scatter.frozen, train.fold
SPEC = frozen.HERE.parent/'tasks/00219-fold-tune.json'
SEEDS, GAPS, ARMS, T = scatter.SEEDS, scatter.GAPS, train.ARMS, train.T
PROBES = ('shift','scatter')
F217 = '7c8748dcbff122e5232fbbd8c692a8eb63fc3132e7e28d7360bf9ac55ccb6c48'
F227 = 'dfea49d5816aefb3aac95004a2c3e4d4c922db07995649704af10bef760d211b'
F228 = 'fb4411d088a10152a970659520d7613f72f4a3d54100bdbfd6c7c3866ff65489'


def source(path, expected):
    assert digest(path/'verified.json') == expected
    data = frozen.load(path/'verified.json')
    assert data['setup'] == digest(path/'setup.json')
    return frozen.load(path/'setup.json'),data


def shifted(inputs, report):
    keys = ('prefix_counts','report_row')
    base = [{**{k:v for k,v in r.items() if k not in keys},
             'target':r['target']-6144,'first':r['first']-6144} for r in inputs['rows']]
    raw = audit217.restore(base)
    rows,ids = shift.move(base,torch.from_numpy(raw),report)
    assert rows == inputs['rows'] and sha256(ids.numpy()).hexdigest() == inputs['stream']
    assert not any(audit217.check_inputs(base,raw,rows,report,inputs['stream']))
    return rows, ids


def fixtures(cache,archive,late,ordinary,placement,fresh):
    """Reuse the original disjoint stream and prior documented document exclusions."""
    assert digest(SPEC.with_suffix('.md')) == frozen.load(SPEC)['plan_sha256']
    assert digest(archive/'verified.json') == scatter.F157
    assert digest(archive/'setup.json') == frozen.load(archive/'verified.json')['setup_sha']
    a,_ = source(late,F217)
    b,base = source(ordinary,scatter.F223)
    c,place = source(placement,F227)
    d,new = source(fresh,F228)
    assert c['late']==F217 and a['stream']==c['stream']
    assert d['f157']==scatter.F157 and a['fixture']==d['f158']==scatter.F158_SETUP
    code = {}
    for earlier in (a,b,c,d):
        assert earlier['code']==frozen.sources(*earlier['code'])
        assert earlier['weights']==c['weights'] and earlier['report']==c['report']
        code.update(earlier['code'])
    code.update(frozen.sources('fold_tune','fold_train','audit231','crossed_graph',
                               'fold_scatter','prompt_shift','audit217','audit228'))
    corpus = frozen.load(archive/'setup.json')['corpus']
    manifest = story_corpus.prepare(cache)
    assert all(v==corpus[k] for k,v in manifest.items())
    assert corpus['overlaps']==corpus['shift_errors']==0
    assert not set(corpus['shards']).intersection(['data01.json',*d['selection']['shards']])
    report = frozen.inputs(cache,archive,'report')
    probes = dict(shift=shifted(a,report),scatter=scatter.fixtures(fresh,cache))
    rows = [r for records,_ in probes.values() for r in records]
    assert len({r['doc'] for r in rows})==len({r['template'] for r in rows})==512
    assert set(r['report_row'] for r in rows)==set(range(512,1024))
    assert all([r['group'] for r in cases[0]]==[2]*128+[3]*128 for cases in probes.values())
    stream = np.memmap(cache/'train.bin',mode='r',dtype=np.uint8)
    inputs,orders = {},{}
    for s in SEEDS:
        inputs[s],orders[s] = train.batches(stream,s)
    metadata = dict(spec_sha256=digest(SPEC),code=code,orders=orders,
                    gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                    weights=c['weights'],corpus=manifest,shift=a['stream'],scatter=d['stream'],
                    references=[scatter.F157,F217,scatter.F223,F227,F228])
    assert metadata['gpu']=='NVIDIA GeForce RTX 4090' and torch.cuda.device_count()==1
    assert metadata['torch']==c['torch'] and torch.get_float32_matmul_precision()=='highest'
    refs = dict(text=base['records'],shift=place['results'],scatter=new['results'])
    return metadata,inputs,probes,torch.tensor(report[256*T:288*T+1],device='cuda',dtype=torch.long),refs


@torch.inference_mode()
def measure(m,arm,probes,report,previous=None):
    """Always evaluate with the archived F223 FP32 kernels, including after BF16 training."""
    fold.install(m.eval(),arm)
    actual = front.src.text_score(m,report,previous is not None)
    if previous is not None:
        for k,v in actual.items():
            np.testing.assert_allclose(v,previous['text'][k],atol=1e-6,rtol=0)
        actual = previous['text']
    entry = dict(text=actual)
    for p,(rows,ids) in probes.items():
        raw = scatter.score(m,rows,ids,independent=previous is not None)
        if previous is not None:
            np.testing.assert_allclose(raw,previous[p]['scores'],atol=1e-6,rtol=0)
            raw = np.asarray(previous[p]['scores'])
        data = entry[p] = dict(scores=raw.tolist())
        for gap,sl in GAPS.items():
            data[gap] = scatter.group(rows[sl],raw[sl])
    return entry


def show(s,k,a,item):
    print(s,k,a,round(item['text']['bpb'],6),
          [(p,item[p]['medium']['both'],item[p]['far']['both']) for p in PROBES],flush=True)


def preflight(out,cache,archive,meta,inputs,probes,report,refs):
    samples = defaultdict(list)
    held = np.memmap(cache/'report.bin',dtype=np.uint8,mode='r')[1:].reshape(-1,T)
    reserved = {sha256(x).digest() for x in held}
    raw = np.memmap(cache/'train.bin',dtype=np.uint8,mode='r')
    for s in SEEDS:
        obs = inputs[s].view(-1,T+1).numpy()
        assert len(obs)==10000
        for ix,row in zip(train.schedule(s),obs,strict=True):
            correct = np.array_equal(row,raw[ix*T:ix*T+T+1])
            samples['training'].append(int(not correct or sha256(row[1:]).digest() in reserved))
    for prior in (1,4):
        front.check_layout(T,prior,'Fold128')
        output,grad = train.derivative(prior)
        samples['output'].append(output)
        samples['gradient'].extend(grad)
    print('Fold BF16 relative errors',dict(output=samples['output'],gradient=samples['gradient']),flush=True)
    fold.geometry.cache_clear()
    tests = {}
    for s,a in train.ORDER:
        m = train.install(frozen.frozen(archive,int(s)),a)
        tests[s+'-'+a] = stats = train.pilot(m,inputs[s][:24].cuda())
        for group in ('future','visible','optimizer'):
            samples[group].append(stats[group])
        print('Disposable',s,a,stats,flush=True)
        del m
        gc.collect()
    baseline = {}
    for s in SEEDS:
        records = baseline[s] = {}
        m = frozen.frozen(archive,int(s))
        for a in ARMS:
            item = records[a] = measure(m,a,probes,report)
            show(s,0,a,item)
            old = refs['text'][s][a]['text']['windows']
            samples['text'].extend(abs(np.array(item['text']['windows'])-old))
            for p,(rows,ids) in probes.items():
                expected = refs[p][s][a]
                raw = np.array(item[p]['scores'])
                samples[p].extend(abs(raw-expected['scores']).ravel())
                pilot = [0,128]
                check = scatter.score(m,[rows[i] for i in pilot],ids[pilot],True)
                samples['audit'].extend(abs(check-raw[pilot]).ravel())
                for gap in GAPS:
                    n = item[p][gap]['both']
                    samples['wins'].append(abs(n-expected[gap]['both']))
                    if a=='Dense':
                        samples['dense'].append(n)
                        samples['effect'].append(item[p][gap]['median'])
        del m
    spec = frozen.load(SPEC)
    obs = shift.observations(spec,samples)
    print('Admission',obs,flush=True)
    write(out/'initial.json',baseline)
    write(out/'setup.json',dict(**meta,observations=obs,pilots=tests,initial=digest(out/'initial.json')))
    assert shift.admitted(spec,obs)


def draws(probes):
    rng = np.random.default_rng(231)
    table = dict(text=rng.integers(0,32,size=(5000,32)))
    for p,(rows,_) in probes.items():
        table[p] = {g:scatter.draw(rows[sl]) if p=='scatter' else rng.integers(0,128,(5000,128))
                    for g,sl in GAPS.items()}
    return table


def interval(changes,ix):
    return dict(diff=float(changes.mean()),ci=np.percentile(changes[ix].mean(1),[2.5,97.5]).tolist())


def comparison(x,y,samples):
    text = np.asarray(x['text']['windows'])-y['text']['windows']
    result = dict(text=interval(text,samples['text']))
    for p in PROBES:
        pairs = result[p] = {}
        for gap,sl in GAPS.items():
            lhs,rhs = (front.src.pairs(np.asarray(r[p]['scores'])[sl]) for r in (x,y))
            diff = lhs-rhs
            pairs[gap] = dict(won=int((diff>0).sum()),lost=int((diff<0).sum()),
                              **interval(diff,samples[p][gap]))
    return result


def decide(results):
    checks = {}
    for s,rows in results.items():
        initial,end = rows['0'],rows['5000']
        anchors = [initial['Dense'],end['Dense']]
        final = end['Fold128']
        stat = checks[s] = dict(text=all(final['text']['bpb']<=a['text']['bpb']+.03 for a in anchors))
        for p in PROBES:
            for g in GAPS:
                assert all(a[p][g]['both']>=80 and a[p][g]['median']>0 for a in anchors)
                n = final[p][g]['both']
                old = initial['Fold128'][p][g]['both']
                good = all(5*n>=4*a[p][g]['both'] for a in anchors)
                if g=='far' and 5*old<4*anchors[0][p][g]['both']:
                    good &= n>old
                stat[p+'-'+g] = good and final[p][g]['median']>0
    ok = all(all(v.values()) for v in checks.values())
    return dict(decision='success' if ok else 'negative',checks=checks)


def main(mode,out,cache,archive,*past):
    if not __debug__:
        raise RuntimeError('Verification must be enabled')
    out.mkdir(exist_ok=True,parents=True)
    meta,inputs,probes,report,refs = fixtures(cache,archive,*past)
    if mode=='preflight':
        return preflight(out,cache,archive,meta,inputs,probes,report,refs)
    assert mode in ('run','verify')
    setup = frozen.load(out/'setup.json')
    assert all(setup[k]==v for k,v in meta.items())
    assert shift.admitted(frozen.load(SPEC),setup['observations'])
    assert setup['initial']==digest(out/'initial.json')
    baseline = frozen.load(out/'initial.json')
    verify = mode=='verify'
    saved = frozen.load(out/'scores.json') if verify else None
    results = {s:{'0':v,**{str(k):{} for k in train.SAVE}} for s,v in baseline.items()}
    records = {}
    for s,a in train.ORDER:
        key = s+'-'+a
        path = out/(key+'.json')
        if not verify:
            model = train.install(frozen.frozen(archive,int(s)),a)
            fold.geometry.cache_clear()
            fit = train.fit(out,model,key,inputs[s])
            del model
            gc.collect()
            write(path,dict(order=meta['orders'][s],**fit))
        info = frozen.load(path)
        assert info['order']==meta['orders'][s]
        records[key] = digest(path)
        for i in ([0,*train.SAVE] if verify else train.SAVE):
            k = str(i)
            m = frozen.frozen(archive,int(s))
            if i:
                pt = out/f'{key}-{k}.pt'
                assert digest(pt)==info['states'][k]
                m.load_state_dict(torch.load(pt,weights_only=True,map_location='cpu'))
            row = saved['results'][s][k][a] if verify else None
            item = results[s][k][a] = measure(m,a,probes,report,row)
            show(s,i,a,item)
            del m
    diffs = {}
    samples = draws(probes)
    for s,checkpoints in results.items():
        diffs[s] = {k:dict(matched=comparison(v['Fold128'],v['Dense'],samples),
                           initial=comparison(v['Fold128'],baseline[s]['Fold128'],samples))
                    for k,v in checkpoints.items()}
    record = dict(setup=digest(out/'setup.json'),fits=records,results=results,changes=diffs,
                  summary=decide(results))
    if verify:
        assert saved==record
        write(out/'audit.json',audit231.check(out,past[0],past[-1]))
    write(out/('verified.json' if verify else 'scores.json'),record)
    print(mode,record['summary'],flush=True)


if __name__=='__main__':
    with front.readers():
        main(sys.argv[1],*map(Path,sys.argv[2:]))
