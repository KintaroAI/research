"""F181. Matched CUDA-graph prefill of a frozen F157 reader at three lengths."""
from pathlib import Path
import random
from statistics import median
import sys
import time

import numpy as np
import torch

from crossed_graph import digest, write
import search_reader as reader
import search_routes as audit
import search_tiled as tiled

SPEC = audit.HERE.parent/'tasks/00169-search-speed.json'
ARMS = ('Full', 'Tree32', 'Time32', 'TimeRecent32')
LENGTHS = (2048, 8192, 32768)
SEED, ROUNDS, REPLAYS = 1461, 12, 3
T, N = reader.T, reader.N


def schedule(length):
    """Each arm occupies each slot and precedes each other arm once per block."""
    rng = random.Random(181 + length)
    for _ in range(ROUNDS//4):
        arms = rng.sample(ARMS, 4)
        for r in rng.sample(range(4), 4):
            yield [arms[(j+r) % 4] for j in (0, 1, 3, 2)]


def prompts(raw, length):
    count = ROUNDS*REPLAYS
    x = raw[80*T:80*T+count*length].reshape(count, length)
    assert len(set(map(bytes, x))) == count
    return x


def bind(cache, archive, old):
    assert digest(SPEC.with_suffix('.md')) == audit.load(SPEC)['plan_sha256']
    setup, evidence = audit.load(old/'setup.json'), audit.load(old/'verified.json')
    assert evidence['setup'] == digest(old/'setup.json')
    assert setup['code'] == audit.sources(*setup['code'])
    assert setup['spec_sha256'] == digest(tiled.SPEC)
    assert setup['weights'][str(SEED)] == audit.WEIGHTS[SEED]
    for seed, rec in evidence['seeds'].items():
        for arm, fields in rec['arms'].items():
            assert digest(old/f'{seed}-{arm}.npy') == fields['sha']
    assert torch.cuda.device_count() == 1 and '4090' in torch.cuda.get_device_name()
    assert torch.cuda.is_bf16_supported() and torch.get_float32_matmul_precision() == 'highest'
    report = audit.inputs(cache, archive, 'report')
    validation = audit.inputs(cache, archive)
    text = report[64*T:80*T+1]
    assert np.array_equal(text[1:].reshape(N,T),
                          np.stack([report[i*T+1:(i+1)*T+1] for i in range(64,80)]))
    for length in LENGTHS:
        prompts(report, length)
    meta = dict(spec_sha256=digest(SPEC), prior=digest(old/'verified.json'),
                inputs=audit.STREAM, weights=audit.WEIGHTS[SEED],
                device=torch.cuda.get_device_name(), uuid=str(torch.cuda.get_device_properties(0).uuid),
                torch=str(torch.__version__), cuda=torch.version.cuda,
                code=audit.sources('search_speed','crossed_graph','check_story_depth',*setup['code']))
    return meta, torch.as_tensor(validation,device='cuda'), report


def predict(model, x, arm):
    with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        z = tiled.predict(model,x,arm)
    assert z.dtype == torch.bfloat16 and z.shape == (len(x),256)
    return z


class Prefill:
    """One private graph per arm and length. Copy results before the next call."""
    def __init__(self, model, x, arm):
        self.buf = x.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):
                predict(model,self.buf,arm)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):
                self.z = predict(model,self.buf,arm)
            self.graph.replay()
        torch.cuda.current_stream().wait_stream(stream)

    def __call__(self, x):
        self.buf.copy_(x)
        self.graph.replay()
        return self.z

    def pool_bytes(self):
        segments = torch.cuda.memory_snapshot(self.graph.pool())
        total = sum(s['total_size'] for s in segments)
        assert total >= self.z.numel()*self.z.element_size()
        return total


def compare(runner, model, arm, x):
    """Edit inside a 32-byte tile, checking the pre-edit prefix and new suffix."""
    cut = len(x)//2+9
    edited = x.clone()
    edited[cut:] = 255 - edited[cut:]
    a = runner(x).clone()
    b = runner(edited).clone()
    delta = (a.float()-b.float()).abs()
    ref = predict(model, edited, arm)
    diff = float((ref.float()-b.float()).abs().max())
    change = float(delta[cut:].max())
    prefix = float(delta[:cut].max())
    assert change > .001 and max(diff,prefix) <= .0001
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return dict(change=change, graph=diff, prefix=prefix), a.float()


def preflight(model, validation):
    records = {}
    for length in LENGTHS:
        x = validation[:length]
        for arm in ARMS:
            runner = Prefill(model,x,arm)
            row, z = compare(runner,model,arm,x)
            if length == T:
                y = validation[1:T+1]
                native = tiled.predict(model,x,arm)
                tv = (native.softmax(-1)-z.softmax(-1)).abs().sum(-1).mean()/2
                row.update(bpb=float(reader.score(z,y)[:,0].mean()), tv=float(tv),
                           loss=reader.check_score(z,y))
                assert tv < .05 and row['loss'] <= .0001
            records[f'{length}-{arm}'] = row
            print(length,arm,row,flush=True)
            del runner
    full = records[f'{T}-Full']['bpb']
    assert full < 1
    def field(key, op):
        vals = [r[key] for r in records.values() if key in r]
        return op(vals),len(vals)
    values = [(0,1),(0,N*T),(full,T),field('change',min),field('graph',max),
              field('tv',max),field('loss',max)]
    spec = audit.load(SPEC)
    gates = spec['input']+spec['control']+spec['measurement']
    obs = [dict(metric=g['metric'],group=g['group'],count=n,value=v)
           for g,(v,n) in zip(gates,values,strict=True)]
    return dict(checks=records,observations=obs)


def eager_bytes(model, x, arm):
    """Extra live allocator bytes over the loaded model and resident inputs."""
    predict(model,x,arm)
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    z = predict(model,x,arm)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()-base
    assert peak >= z.numel()*z.element_size()
    return peak


def benchmark(model, raw, length):
    """One synchronized wall and GPU interval per arm and round."""
    batch = torch.as_tensor(prompts(raw,length), device='cuda')
    # Warm up and measure eager memory before allocating any private graph pool.
    memory = {k:dict(eager_bytes=eager_bytes(model,batch[0],k)) for k in ARMS}
    ops = {k:Prefill(model,batch[0],k) for k in ARMS}
    for k,op in ops.items():
        memory[k]['pool_bytes'] = op.pool_bytes()
        for x in batch[:8]:
            op(x)
        torch.testing.assert_close(op(batch[-1]),predict(model,batch[-1],k),rtol=0,atol=.0001)

    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    stop.record()
    torch.cuda.synchronize()
    trials, signatures = [], []
    for round_no,order in enumerate(schedule(length)):
        xs = batch[round_no*REPLAYS:(round_no+1)*REPLAYS].unbind()
        results = {}
        for k in order:
            op = ops[k]
            torch.cuda.synchronize()
            begin = time.perf_counter_ns()
            start.record()
            for x in xs:
                op(x)
            stop.record()
            stop.synchronize()
            wall = time.perf_counter_ns()-begin
            results[k] = dict(wall_ms=wall/1e6/REPLAYS, event_ms=start.elapsed_time(stop)/REPLAYS)
        trials.append(dict(order=order,times=results))
        # Each output buffer still contains this round's third prompt.
        signatures.append(torch.stack([ops[k].z[-1] for k in ARMS]))
    sig = torch.stack(signatures).float().cpu().numpy()
    assert np.isfinite(sig).all() and sig.shape == (ROUNDS,len(ARMS),256)
    return dict(memory=memory,rounds=trials), sig


def analyze(length, timing):
    rounds = timing['rounds']
    assert [r['order'] for r in rounds] == list(schedule(length))
    assert all(set(row['times']) == set(ARMS) for row in rounds)
    stats = {}
    for arm in ARMS:
        mem = timing['memory'][arm]
        assert mem['pool_bytes'] > 0 and mem['eager_bytes'] > 0
        stats[arm] = info = dict(memory=mem)
        for unit in ('wall_ms','event_ms'):
            values = [r['times'][arm][unit] for r in rounds]
            assert all(np.isfinite(t) and t>0 for t in values)
            ratios = [v/r['times']['Full'][unit] for v,r in zip(values,rounds,strict=True)]
            info[unit] = dict(median=median(values), ratio=median(ratios),
                              faster=sum(q<1 for q in ratios), ratios=ratios)
    return stats


def decision(cost, quality):
    tests = {}
    for name in ('Tree32','Time32'):
        wall = cost[str(max(LENGTHS))][name]['wall_ms']
        faster = wall['faster'] >= 10 and wall['ratio'] < 1
        gap = quality[name]['bpb']-quality['Full']['bpb']
        tests[name] = dict(faster=faster,gap=gap,passed=faster and gap <= .05)
    result = 'negative'
    if any(row['faster'] for row in tests.values()):
        result = 'inconclusive'
    if any(row['passed'] for row in tests.values()):
        result = 'success'
    return result, tests


def quality(model, raw, out, arm, verify):
    """Run under graph capture and independently check every next-byte score."""
    text = torch.as_tensor(raw[64*T:80*T+1],device='cuda')
    op = Prefill(model,text[:T],arm)
    values, errors = [], []
    for x in text.unfold(0,T+1,T):
        logits = op(x[:-1]).float()
        errors.append(reader.check_score(logits,x[1:]))
        values.append(reader.score(logits,x[1:]))
    assert max(errors) <= .0001
    data = torch.stack(values).cpu().numpy()
    path = out/f'{arm}.npy'
    if verify:
        np.testing.assert_array_equal(data,np.load(path,allow_pickle=False))
    else:
        np.save(path,data)
    return dict(reader.describe(data),sha=digest(path),max_score_error=max(errors))


def check_signatures(model, raw, length, sig):
    """Repeat the third input of every timed group in eager mode."""
    batch = torch.as_tensor(prompts(raw,length),device='cuda')
    assert sig.shape == (ROUNDS, len(ARMS), 256) and np.isfinite(sig).all()
    for j,x in enumerate(batch[REPLAYS-1::REPLAYS]):
        for i,k in enumerate(ARMS):
            ref = predict(model,x,k)[-1].float().cpu().numpy()
            np.testing.assert_array_equal(ref,sig[j,i])


@torch.inference_mode()
def main(mode, out, cache, archive, old):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    begin = time.monotonic()
    meta, validation, raw = bind(cache,archive,old)
    model = audit.frozen(archive,SEED)
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    out.mkdir(exist_ok=True,parents=True)
    setup = out/'setup.json'
    if mode == 'preflight':
        write(setup,dict(meta,**preflight(model,validation)))
        return
    assert mode in ('run','verify')
    admitted = audit.load(setup)
    assert all(admitted[k]==v for k,v in meta.items())
    verify = mode == 'verify'
    paths, costs = {}, {}
    for length in LENGTHS:
        name = str(length)
        path = out/f'time-{name}.json'
        sigs = out/f'last-{name}.npy'
        if verify:
            rec = audit.load(path)
            check_signatures(model,raw,length,np.load(sigs,allow_pickle=False))
        else:
            rec, sig = benchmark(model,raw,length)
            np.save(sigs,sig)
            write(path,rec)
        paths[name] = dict(timing=digest(path),signatures=digest(sigs))
        costs[name] = analyze(length,rec)
        for arm,stats in costs[name].items():
            wall = stats['wall_ms']
            print(length,arm,'wall ms, GPU ms, ratio, wins, eager MiB, pool MiB',
                  *[round(v,5) for v in (wall['median'],stats['event_ms']['median'],
                    wall['ratio'],wall['faster'],stats['memory']['eager_bytes']/2**20,
                    stats['memory']['pool_bytes']/2**20)],flush=True)
    scores = {a:quality(model,raw,out,a,verify) for a in ARMS}
    status, tests = decision(costs,scores)
    obj = dict(setup=digest(setup),paths=paths,cost=costs,quality=scores,decision=status,tests=tests)
    for k,s in scores.items():
        print(k, 'loss', round(s['bpb'],6), 'error', round(s['error'],6))
    if verify:
        assert obj == audit.load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),obj)
    print(mode,status,round(time.monotonic()-begin,2),'s',flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
