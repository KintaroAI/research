"""F244. Full prompt timings and 8K decision fidelity under BF16 autocast."""
from collections import defaultdict
from pathlib import Path
import sys
import time

import numpy as np
import torch

import audit244 as audit
from crossed_graph import digest,write
import path_prefill as prev
from path_prefill import frozen,scatter,shift,src,fold,T
import precision_kernel as kernel

SPEC = frozen.HERE.parent/'tasks/00232-path-precision.json'
F240 = '028560ac657645c87aff3fb4cdc17ff45de203e7ec7f3c451bcccb76c4238bcc'
ARMS = kernel.ARMS


def bind(cache,archive,prior,base,scattered,forest,paths,full):
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    meta,cases,pilots,report,_,_ = prev.bind(cache,archive,prior,base,scattered,forest,paths)
    assert digest(full/'verified.json')==F240
    ref = frozen.load(full/'verified.json')
    assert ref['fidelity'] and ref['setup']==digest(full/'setup.json')
    check = frozen.load(full/'setup.json')
    assert all(check[k]==v for k,v in meta.items())
    assert shift.admitted(frozen.load(prev.SPEC),check['observations'])
    assert torch.cuda.is_bf16_supported() and torch.backends.cuda.is_flash_attention_available()
    meta['code'].update(frozen.sources('precision_kernel','path_precision','audit244','test_path_precision'))
    meta.update(spec_sha256=digest(SPEC),f240=F240)
    return meta,cases,pilots,report,ref['results']


class Graph:
    """Capture all dynamic work. Each replay overwrites its own private output."""
    def __init__(self,model,arm,x):
        model = kernel.install(model,arm)
        self.buf = x.clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side),kernel.precision():
            for _ in range(3):
                model(self.buf)
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            eager = model(self.buf)
            self.eager_peak = torch.cuda.max_memory_allocated()-before
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=side):
                self.output = model(self.buf)
            self.graph.replay()
        torch.cuda.current_stream().wait_stream(side)
        assert torch.isfinite(eager).all() and torch.equal(self.output,eager)
        self.pool = sum(s['total_size'] for s in torch.cuda.memory_snapshot(self.graph.pool()))
        assert self.pool>=self.output.nbytes

    def __call__(self,x):
        self.buf.copy_(x)
        self.graph.replay()
        return self.output


def graph_checks(model,arm,x,obs):
    g = Graph(model,arm,x)
    cut = x.shape[1]//2+11
    changed = x.clone()
    changed[:,cut:] = (changed[:,cut:]+67)%256
    initial = g(x).clone()
    other = g(changed)
    with kernel.precision():
        eager = model(changed)
    obs['graph'].append((other.float()-eager.float()).abs().max().item())
    delta = (initial.float()-other.float()).abs()
    obs['future'].append(delta[:,:cut].max().item())
    obs['visible'].append(delta[:,cut:].max().item())


def benchmark(model,report):
    result = {}
    for t in audit.LENGTHS:
        batches = report[:-1].view(-1,2,t).unbind()
        readers = {arm:Graph(model,arm,batches[0]) for arm in ARMS}
        trials = []
        for order in audit.ORDERS:
            row = []
            for arm in order:
                step = readers[arm]
                step(batches[0])
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                for x in batches:
                    last = step(x)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-start
                peak = torch.cuda.max_memory_allocated()
                assert torch.isfinite(last).all()
                row.append(dict(arm=arm,seconds=elapsed,peak=peak,resident=before))
            trials.append(row)
        timing = prev.summarize_time(trials)
        # Remove process-wide peaks from the per-arm comparison. All
        # graphs are simultaneously resident for order-balanced replay.
        for arm in ARMS:
            timing[arm].pop('peak')
            timing[arm].update(pool=readers[arm].pool,eager=readers[arm].eager_peak)
        result[str(t)] = dict(trials=trials,summary=timing)
        print('time',t,[(a,round(timing[a]['seconds'],5),round(timing[a]['speedup'],3))
                        for a in ARMS],flush=True)
        del last,step,readers
    return result


def preflight(archive,pilot,ref):
    obs = defaultdict(list)
    obs['layout'] = list(audit.layouts())
    rows,ids = pilot
    x = ids.flatten(0,2).long().cuda()
    batch,positions,_,_ = prev.previous.requests(rows)
    for s in scatter.SEEDS:
        obs['dense'].append(ref[s]['records']['Dense']['both'])
        model = frozen.frozen(archive,int(s))
        for arm in ARMS:
            audit.watch(model,arm,x,obs,batch,positions)
        print('pilot',s,obs['rms'][-12:],obs['paths'][-1],flush=True)
        for t in audit.LENGTHS:
            sample = x.flatten()[:2*t].view(2,t)
            for arm in ARMS:
                graph_checks(model,arm,sample,obs)
            print('captured',s,t,flush=True)
        del model
    return shift.observations(frozen.load(SPEC),obs)


def names(model,arm,rows,ids,independent):
    """Run full prompts before selecting any scored positions for the auditor."""
    record = {}
    kernel.install(model,arm,record if arm=='Key4' else None)
    raw = []
    matched = total = 0
    def qkv(_,args,z):
        record['z'] = z.unflatten(-1,(4,3,64))
    handle = model.layers[-1].qkv.register_forward_hook(qkv) if arm=='Key4' else None
    try:
        for j in range(0,len(rows),2):
            x = ids[j:j+2].flatten(0,2).long().cuda()
            with kernel.precision():
                logits = model(x)
            bi,pi,_,_ = prev.previous.requests(rows[j:j+2])
            y = x[bi,np.asarray(pi)+1]
            raw.append(prev.previous.reduce_scores(logits[bi,pi],y,bi,2,independent))
            if arm=='Key4':
                ok,n = audit.routes(record['z'],record['paths'],bi,pi)
                matched += ok
                total += n
                record.clear()
    finally:
        if handle is not None:
            handle.remove()
        kernel.install(model,arm)
    return np.concatenate(raw),dict(matched=matched,total=total)


def measure(model,cases,report,old,previous=None):
    rows,ids = cases
    records,raw = {},{}
    for arm in ARMS:
        values,paths = names(model,arm,rows,ids,previous is not None)
        with kernel.precision():
            loss = src.text_score(model,report,previous is not None)
        if previous is not None:
            past = previous['records'][arm]
            np.testing.assert_allclose(values,past['scores'],rtol=0,atol=1.e-6)
            for k in ('windows','bpb','edge'):
                np.testing.assert_allclose(loss[k],past['text'][k],rtol=0,atol=1.e-8)
            values,loss = np.asarray(past['scores']),past['text']
        raw[arm] = values
        fp = old['records'][arm]
        compare = prev.compare(values,fp)
        compare['extra_bpb'] = loss['bpb']-fp['text']['bpb']
        r = records[arm] = dict(shift.describe(values,rows),scores=values.tolist(),
                                text=loss,fp32=compare)
        print(arm,r['both'],loss['bpb'],compare,paths,flush=True)
    assert ARMS[-1]=='Key4' and paths['total']>0
    draws = np.random.default_rng(244).integers(0,len(rows),(5000,len(rows)))
    text = np.random.default_rng(244).integers(0,32,(5000,32))
    r['vs_recent'] = shift.paired(raw['Key4'],raw['Recent'],draws)
    r['text_gain'] = {a:fold.paired(records,a,'Key4',text) for a in ('Recent','Dense')}
    return records,paths


def validate_timing(timing):
    assert list(timing)==list(map(str,audit.LENGTHS))
    for record in timing.values():
        reduced = prev.summarize_time(record['trials'])
        for arm,r in reduced.items():
            item = record['summary'][arm]
            r.pop('peak')
            assert all(item[k]==v for k,v in r.items())
            assert item['pool']>0 and item['eager']>0


@torch.inference_mode()
def main(mode,out,cache,archive,*sources):
    if not __debug__:
        raise RuntimeError('checks must be enabled')
    meta,cases,pilots,report,ref = bind(cache,archive,*sources)
    setup = out/'setup.json'
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        obs = preflight(archive,pilots,ref)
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
    fidelity = quality = speed = True
    for s in scatter.SEEDS:
        model = frozen.frozen(archive,int(s))
        previous = saved['results'][s] if replay else None
        records,paths = measure(model,cases,report,ref[s],previous)
        timing = previous['timing'] if replay else benchmark(model,report)
        validate_timing(timing)
        fidelity &= paths['matched']/paths['total']>=.999
        k = records['Key4']
        quality &= (k['vs_recent']['gain']>=.05 and k['vs_recent']['ci'][0]>0 and
                    k['text_gain']['Recent']['gain']>=-.005 and k['fp32']['extra_bpb']<=.005)
        speed &= timing[str(T)]['summary']['Key4']['speedup']>=1.25
        results[s] = dict(records=records,paths=paths,timing=timing)
        del model
    data = dict(setup=digest(setup),results=results,paths=fidelity,quality=quality,speed=speed,
                decision='success' if fidelity and quality and speed else 'negative')
    audit.verify(data,ref)
    if replay:
        assert data==saved
    write(out/('verified.json' if replay else 'scores.json'),data)
    print(mode,data['decision'],fidelity,quality,speed)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
