"""F247. Byte-at-a-time search on frozen TinyStories with matched page reductions."""
from collections import defaultdict
from itertools import permutations
from pathlib import Path
import sys
import time

import numpy as np
import torch
import triton

from crossed_graph import digest, write
import audit232
import audit247
import forest_stream as old
import key4_kernel as parallel
from online_paths import Stream

frozen, gates, T = old.frozen, old.gates, old.T
ARMS = audit247.ARMS
SPEC = frozen.HERE.parent/'tasks/00235-path-stream.json'
F232 = '113c1f5172b192a3e3bcbcba37fbd7db5efe8c8fb70415f52c7890e01dc4ff15'
F240 = '028560ac657645c87aff3fb4cdc17ff45de203e7ec7f3c451bcccb76c4238bcc'


def bind(cache, archive, prior, prompt):
    meta, data = old.bind(cache, archive)
    for root, sha in ((prior, F232), (prompt, F240)):
        assert digest(root/'verified.json')==digest(root/'scores.json')==sha
        assert digest(root/'setup.json')==frozen.load(root/'verified.json')['setup']
        ref = frozen.load(root/'setup.json')
        assert ref['code']==frozen.sources(*ref['code'])
        assert ref['uuid']==meta['uuid'] and ref['torch']==str(torch.__version__)
        meta['code'].update(ref['code'])
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    meta.update(spec_sha256=digest(SPEC), weights=ref['weights'], f232=F232, f240=F240,
                triton=triton.__version__)
    meta['code'].update(frozen.sources('path_stream', 'online_paths', 'audit247', 'test_path_stream'))
    return meta, data


def compare(stream, tokens, y, ref, arm):
    actual = old.collect(stream, tokens)
    counts = stream.counters()
    audit232.counters('Recent' if arm=='Key4' else arm, counts)
    assert counts['archive'] <= 32*2**20
    assert counts['stored']==(2*counts['merges'][3] if arm=='Key4' else 0)
    rec = old.metrics(actual, ref, y)
    audit232.check_scores(actual.cpu().numpy(), ref.cpu().numpy(), y.cpu().numpy(), rec)
    err = (actual.double()-ref.double()).abs().amax(1)
    ix = torch.where(err>.001)[0]
    rec.update(counts=counts, exceptions=len(ix), outliers=[[int(i), float(err[i])] for i in ix])
    return actual, rec


def benchmark(streams, tokens, last):
    for arm, stream in streams.items():
        stream.reset(tokens)
        assert torch.equal(stream.stream(), last[arm])
    trials = []
    for order in permutations(ARMS):
        elapsed = {}
        for arm in order:
            stream = streams[arm]
            stream.reset(tokens)
            torch.cuda.synchronize()
            start = time.perf_counter()
            y = stream.stream()
            torch.cuda.synchronize()
            elapsed[arm] = time.perf_counter()-start
            assert int(stream.t.item())==T and torch.equal(y, last[arm])
        trials.append(dict(order=list(order), seconds=elapsed))
        print('clock', elapsed, flush=True)
    return trials


def summarize(trials):
    cols = {a: np.array([v['seconds'][a] for v in trials]) for a in ARMS}
    return {a: dict(us=float(np.median(t)*1e6/T),
                    relative={b: float(np.median(u/t)) for b, u in cols.items()})
            for a, t in cols.items()}


def evaluate(archive, seed, inputs, mode, facts, prior):
    model = frozen.frozen(archive, int(seed))
    streams = {arm: Stream(model, arm, T) for arm in ARMS}
    pilot = mode=='preflight'
    window = inputs[:T+1] if pilot else inputs[T:]
    x, y = window[:-1], window[1:]
    scores, last = {}, {}
    for arm, stream in streams.items():
        stream.capture()
        reference = parallel.install(model, arm)(x[None])[0]
        actual, r = compare(stream, x, y, reference, arm)
        scores[arm] = r
        last[arm] = actual[-1]
        print(seed, arm, r['stream'], r['parallel'], r['max'], r['exceptions'], flush=True)
        if pilot:
            facts['cache'].append(0)
            facts['loss'].append(abs(r['stream']-r['parallel']))
            if arm=='Key4':
                facts['exception'].append(r['exceptions'])
                altered = x.clone()
                altered[4096:] ^= 255
                other = old.collect(stream, altered)
                diff = (other-actual).abs()
                facts['suffix'].append(float(diff[:4096].max()))
                facts['visible'].append(float(diff[4096:].max()))
            else:
                facts['fixed'].append(r['max'])
    if pilot:
        return scores
    trials = prior['trials'] if prior else benchmark(streams, x, last)
    timing = summarize(trials)
    ok = all(s['exceptions'] <= (8 if a=='Key4' else 0)
             and abs(s['stream']-s['parallel'])<=.0001 for a, s in scores.items())
    result = dict(quality=scores, trials=trials, timing=timing, fidelity=ok,
                  speed=timing['Key4']['relative']['Dense']>=1.25)
    audit247.recount(result)
    print(seed, timing, flush=True)
    return result


@torch.inference_mode()
def main(mode, out, cache, archive, *references):
    if not __debug__:
        raise RuntimeError('Keep checks enabled')
    out.mkdir(parents=True, exist_ok=True)
    meta, inputs = bind(cache, archive, *references)
    setup = out/'setup.json'
    spec = frozen.load(SPEC)
    facts = defaultdict(list)
    old_scores = None
    if mode=='preflight':
        facts.update(audit247.synthetic('cuda'))
    else:
        check = frozen.load(setup)
        assert mode in ('run','verify')
        assert all(check[k]==v for k, v in meta.items())
        assert gates.admitted(spec, check['observations'])
        if mode=='verify':
            old_scores = frozen.load(out/'scores.json')
    results = {s: evaluate(archive, s, inputs, mode, facts,
                           old_scores['results'][s] if old_scores else None)
               for s in ('1461','1462')}
    if mode=='preflight':
        obs = gates.observations(spec, facts)
        write(setup, dict(**meta, observations=obs, pilots=results))
        print(obs)
        return
    ok = all(r['speed'] and r['fidelity'] for r in results.values())
    data = dict(setup=digest(setup), results=results, decision='success' if ok else 'negative')
    if mode=='verify':
        assert data==old_scores
    write(out/('verified.json' if old_scores else 'scores.json'), data)
    print(mode, data['decision'])


if __name__=='__main__':
    main(sys.argv[1], *map(Path, sys.argv[2:]))
