"""F232. Native single-byte Recent and Dense decode against F230 on F157."""
from collections import defaultdict
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

import audit232
import forest_attention as tree
from forest_cache import B, Stream
import prompt_shift as gates
import search_routes as frozen
from crossed_graph import digest, write

SPEC = frozen.HERE.parent/'tasks/00220-forest-stream.json'
SEED, T = 1461, 8192
ARMS = ('Dense', 'Recent')
ORDERS = (ARMS, ARMS[::-1])*3


def bind(cache, archive):
    assert frozen.load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == 'NVIDIA GeForce RTX 3090'
    assert torch.get_float32_matmul_precision() == 'highest'
    raw = frozen.inputs(cache, archive, 'report')[256*T:258*T+1]
    assert len(raw) == 2*T+1
    code = frozen.sources('forest_stream', 'forest_cache', 'test_forest_stream', 'audit232',
                          'forest_attention', 'fold_votes', 'remote_votes', 'offset_attention',
                          'search_routes', 'prompt_shift', 'story_normalized', 'crossed_graph',
                          'crossed', 'check_story_depth')
    meta = dict(code=code, spec_sha256=digest(SPEC), weights=frozen.WEIGHTS[SEED],
                report=frozen.STREAM['report'], gpu=torch.cuda.get_device_name(),
                uuid=str(torch.cuda.get_device_properties(0).uuid),
                torch=str(torch.__version__), cuda=torch.version.cuda)
    return meta, torch.tensor(raw, dtype=torch.long, device='cuda')


def parallel(model, arm, x):
    # This model is used only to score the independently built streams.
    tree.install(model,arm)
    return model(x[None])[0]


def build(model, arm):
    stream = Stream(model, arm, T)
    stream.capture()
    assert len(stream.graphs)
    return stream


def collect(stream, x, weighted=True):
    stream.reset(x)
    actual = stream.stream(save=True, weighted=weighted)
    assert int(stream.t.item()) == T and torch.isfinite(actual).all()
    return actual


def preflight(meta, archive, model, x, cache):
    obs = defaultdict(list)
    obs['identity'] = [int(digest(cache/'report.bin')!=meta['report']),
                       int(digest(archive/f'Dense-{SEED}-final.pt')!=meta['weights'])]
    obs['layout'] = list(audit232.layout(x.device))
    cut = 6505
    edit = x.clone()
    edit[cut:] = (edit[cut:]+167)%256
    oracle = frozen.frozen(archive, SEED)
    for arm in ARMS:
        stream = build(model,arm)
        reference = parallel(oracle,arm,x)
        actual = collect(stream,x)
        audit232.counters(arm,stream.counters())
        errors = (actual-reference).abs().amax(1)
        obs[arm.lower()] = errors.tolist()
        changed = (actual-collect(stream,edit)).abs()
        obs['future'].append(changed[:cut].max().item())
        obs['visible'].append(changed[cut:].max().item())
        if arm=='Recent':
            broken = collect(stream,x,weighted=False)
            obs['damage'].append((broken-reference).abs().max().item())
        print('checked',arm,max(obs[arm.lower()]),flush=True)
        del stream
    return gates.observations(frozen.load(SPEC),obs)


def metrics(z, ref, y):
    assert z.shape == ref.shape == (T,256)
    assert torch.isfinite(z).all() and torch.isfinite(ref).all()
    def loss(a):
        return torch.nn.functional.cross_entropy(a.double(),y).item()/math.log(2)
    err = (z.double()-ref.double()).abs().amax(1)
    return dict(stream=loss(z), parallel=loss(ref), max=err.max().item(),
                boundary=err[::B].max().item(),
                changed=int((z.argmax(1)!=ref.argmax(1)).sum().item()))


def score(out, arm, stream, oracle, window, saved=None):
    x,y = window[:-1],window[1:]
    output = out/(arm+'.npy')
    if saved is None:
        z = collect(stream,x)
        counts = stream.counters()
        # PyTorch graph allocator reservations are distinct from the KV tensors.
        counts['pool'] = sum(s['total_size'] for s in torch.cuda.memory_snapshot(stream.pool))
        np.save(output,z.cpu().numpy(),allow_pickle=False)
    else:
        assert digest(output)==saved['sha']
        z = torch.from_numpy(np.load(output,allow_pickle=False)).cuda()
        counts = saved['counts']
    ref = parallel(oracle,arm,x)
    rec = metrics(z,ref,y)
    audit232.counters(arm,counts)
    audit232.check_scores(z.cpu().numpy(),ref.cpu().numpy(),y.cpu().numpy(),rec)
    rec.update(sha=digest(output),counts=counts)
    if saved is not None:
        assert rec==saved
    print(arm,rec['stream'],rec['parallel'],rec['max'],counts['kv'],flush=True)
    return rec,z[-1].clone()


def summary(trials):
    result = {}
    for arm in ARMS:
        rows = [r for r in trials if r['arm']==arm]
        ms = np.array([r['blocks_ms'] for r in rows])
        sec = np.array([r['seconds'] for r in rows])
        result[arm] = dict(us=float(np.median(sec))*1e6/T,
                           block_ms=float(np.median(ms)), p95_ms=float(np.quantile(ms,.95)),
                           scratch=max(r['scratch'] for r in rows))
    result['gain'] = result['Dense']['us']/result['Recent']['us']
    return result


def benchmark(streams, x, last):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(T//B+1)]
    for arm in ARMS:
        streams[arm].reset(x)
        z = streams[arm].stream(events=events)
        assert torch.equal(z,last[arm])
    trials = []
    for order in ORDERS:
        for arm in order:
            stream = streams[arm]
            stream.reset(x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            start = time.perf_counter()
            z = stream.stream(events=events)
            torch.cuda.synchronize()
            seconds = time.perf_counter()-start
            scratch = torch.cuda.max_memory_allocated()-before
            ms = [a.elapsed_time(b) for a,b in zip(events,events[1:])]
            assert torch.equal(z,last[arm]) and int(stream.t.item())==T
            trials.append(dict(arm=arm,seconds=seconds,blocks_ms=ms,scratch=scratch))
            print('timed',arm,seconds,flush=True)
    return dict(trials=trials,summary=summary(trials))


def passed(records):
    for arm, r in records.items():
        c = r['counts']
        if r['max'] > .001 or abs(r['stream']-r['parallel']) > .00001:
            return False
        if max(m for row in c['events'] for _,m in row)>1:
            return False
        if arm=='Dense' and c['kv'] != 64*2**20:
            return False
        if arm=='Recent' and c['kv'] > 8.75*2**20:
            return False
    return True


@torch.inference_mode()
def main(mode, out, cache, archive):
    if not __debug__:
        raise RuntimeError('Keep checks enabled')
    meta, data = bind(cache,archive)
    setup = out/'setup.json'
    out.mkdir(parents=True,exist_ok=True)
    if mode=='preflight':
        obs = preflight(meta, archive, frozen.frozen(archive,SEED), data[:T], cache)
        print(obs,flush=True)
        write(setup,dict(**meta,observations=obs))
        return
    assert mode in ('run','verify')
    check = frozen.load(setup)
    assert all(check[k]==v for k,v in meta.items())
    assert gates.admitted(frozen.load(SPEC),check['observations'])
    replay = mode=='verify'
    saved = frozen.load(out/'scores.json') if replay else None
    if not replay:
        assert not (out/'scores.json').exists()
    window = data[T:]
    oracle = frozen.frozen(archive,SEED)
    streams = {}
    if not replay:
        model = frozen.frozen(archive,SEED)
        streams = {a:build(model,a) for a in ARMS}
    records, last = {}, {}
    for arm in ARMS:
        prior = saved['records'][arm] if replay else None
        records[arm],last[arm] = score(out,arm,streams.get(arm),oracle,window,prior)
    clock = saved['clock'] if replay else benchmark(streams,window[:-1],last)
    assert clock['summary']==summary(clock['trials'])
    audit232.check_clock(clock)
    report = dict(setup=digest(setup), records=records, clock=clock,
                  decision='success' if passed(records) else 'negative',
                  speed=clock['summary']['gain']>=1.25)
    if replay:
        assert saved==report
    write(out/('verified.json' if replay else 'scores.json'),report)
    print(mode,report['decision'],clock['summary'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
