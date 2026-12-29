"""F151 self-review. Rescore all saved models and recompute the decision."""
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import check_story_depth as audit
from crossed_graph import digest, write
from qk_scale_model import configure, explicit
import rate_check_verify as previous
from story_attention import inspect

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00139-qk-scale.json'
NAMES = ('Dense', 'Cross', 'DenseRMS', 'CrossRMS')


def benchmark(rows):
    rng, expected = random.Random(151), []
    for r in range(3):
        order = list(NAMES)
        rng.shuffle(order)
        expected.extend((r, name) for name in order)
    assert [(row['round'], row['name']) for row in rows] == expected
    result = {}
    for name in NAMES:
        jobs = [v for v in rows if v['name'] == name]
        ms = np.asarray([v['ms'] for v in jobs])
        assert ms.shape == (3, 5) and np.isfinite(ms).all() and ms.min() > 0
        rounds = np.median(ms, axis=1)
        stats = dict(median_ms=float(np.median(ms)), by_round=rounds.tolist(),
                     peak_MiB=max(job['MiB'] for job in jobs))
        if name.endswith('RMS'):
            plain = result[name[:-3]]
            stats['relative_ms'] = stats['median_ms']/plain['median_ms']
            stats['round_ratios'] = (rounds/np.asarray(plain['by_round'])).tolist()
        result[name] = stats
    return result


def compare(plain, norm):
    mode, delta, passed = 'inconclusive', None, False
    if plain['collapse']:
        mode = 'rescue'
        if norm['usable']:
            delta = norm['validation'][-1]['bpb'] - plain['best']
    elif plain['usable']:
        mode = 'preservation'
        if norm['usable']:
            delta = norm['report']['bpb']-plain['report']['bpb']
    if delta is not None:
        passed = delta <= .05+1e-12
    return dict(mode=mode, delta=delta, passed=passed,
                low_saturation=norm['usable'] and norm['max_saturation'] <= 5)


def decision(fits):
    pairs = {name: compare(fits[name], fits[name+'RMS']) for name in NAMES[:2]}
    trial = (pairs['Dense']['mode'] == 'rescue' and
             all(p['passed'] and p['low_saturation'] for p in pairs.values()))
    return dict(pairs=pairs, trial=trial)


@torch.no_grad()
def attention(path, name, inputs, final):
    model = configure(audit.load_model(path, name.removesuffix('RMS')), name).double()
    row = inspect(model, inputs[:8], model.kind)
    assert row['n'] == 512 and 0 <= row['near_one'] <= 512
    assert 0 <= row['bits'] <= 11 and math.isfinite(row['max_error'])
    if final:
        # A separate full four-layer forward, including channel regrouping.
        predicted = model(inputs[:1])[0]
        reference = explicit(model, inputs[0], name)
        torch.testing.assert_close(predicted, reference, rtol=1e-7, atol=1e-7)
        row['final_logit_error'] = float((reference-predicted).abs().max())
    return row


def audit_record(name, record, meta, signature):
    assert record['seed'] == 1461 and record['draws'] == audit.draw_sha(1461) == meta['draws']
    assert record['initial'] == meta['initial'][name.removesuffix('RMS')]
    lr = (.0015*np.minimum(1., np.arange(1, 20001)/1000)).astype('f4')
    assert record['lr_sha'] == audit.sha256(lr).hexdigest() == meta['lr_sha']
    n = len(record['trace'])
    assert n % 100 == 0 and n <= 20000
    stop = record.get('stop')
    if stop:
        assert stop['step'] in (n, n+100) and 'nonfinite' in stop['reason']
    else:
        assert n == 20000
    steps = [i for i in previous.CHECKS if i <= n]
    if stop and stop['reason'] == 'nonfinite validation':
        steps.pop()
    assert [v['step'] for v in record['validation']] == steps
    trace = np.asarray(record['trace']).reshape(n, 2)
    assert np.isfinite(trace).all() and np.all(trace >= 0)
    groups = trace.reshape(-1, 100, 2).mean(1)
    result = dict(updates=n, training=groups.tolist(), stop=stop)
    if n:
        peak = int(groups[:, 1].argmax())
        result.update(peak_norm=float(groups[peak, 1]), peak_end=100*(peak+1))
    if name == 'Dense':
        assert record['name'] == 'graph-high' and not stop
    else:
        assert record['name'] == name and record['setup'] == signature
        assert record['params'] == audit.f143.parameters(name.removesuffix('RMS'))
        clocks = np.asarray(record['seconds'])
        assert len(clocks)*100 == n and np.isfinite(clocks).all() and np.all(clocks > 0)
        result.update(seconds=float(clocks.sum()), actual_ms=float(clocks.sum()*1000/n) if n else None)
    return result


@torch.no_grad()
def audit_fit(out, base, name, held, meta, signature):
    plain = name.removesuffix('RMS')
    root, stem = (base, 'graph-high') if name == 'Dense' else (out, name)
    path = root/f'{stem}.json'
    record = json.loads(path.read_text())
    if name == 'Dense':
        assert digest(path) == meta['dense']['record_sha']
        assert record['validation'] == meta['dense']['validation'] and record['report'] == meta['dense']['report']
    result = audit_record(name, record, meta, signature)
    if record.get('stop', {}).get('reason') == 'nonfinite training':
        assert not torch.isfinite(torch.load(root/f'{stem}-nonfinite.pt', weights_only=True)).all()
    data = held['validation'][0].cpu()
    observations = []
    for row in record['validation']:
        n = row['step']
        file = root/f'{stem}-{n}.pt'
        assert digest(file) == row['sha']
        model = configure(audit.load_model(file, plain), name)
        if n == 0:
            start = torch.cat([p.detach().flatten() for p in model.parameters()])
            assert audit.sha256(start.numpy()).hexdigest() == record['initial']
        model.cuda()
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            audit.score(model, held['validation'], row)
            if n == 20000 and 'report' in record:
                audit.score(model, held['report'], record['report'])
        stats = attention(file, name, data, n == 20000)
        observations.append(dict(**row, attention=stats))
        print(name, n, 'saturated', stats['near_one'], 'bits', stats['bits'])
    result.update(previous.decision(record))
    late = [r['attention']['near_one'] for r in observations if r['step'] >= 6000]
    result.update(max_saturation=max(late, default=None), validation=observations,
                  report=record.get('report'), record_sha=digest(path))
    return result


def verify(out, cache, base):
    setup = out/'setup.json'
    signature = digest(setup)
    evidence = json.loads(setup.read_text())
    spec = json.loads(SPEC.read_text())
    assert evidence['spec_sha256'] == digest(SPEC)
    assert evidence['f148'] == digest(base/'verified.json') and evidence['f148'] in spec['setup']
    archived = json.loads((base/'verified.json').read_text())
    assert archived['fits']['graph-high'] == evidence['dense']
    assert digest(base/'setup.json') == archived['setup']
    assert torch.cuda.device_count() == 1 and 'RTX 3090' in torch.cuda.get_device_name()
    assert evidence['torch'] == torch.__version__ and evidence['gpu'] == torch.cuda.get_device_name()
    baseline = json.loads((base/'setup.json').read_text())
    for group in [baseline['source'], archived['source'], evidence['source']]:
        for name, checksum in group.items():
            assert digest(HERE/(name+'.py')) == checksum
    sys.path.insert(0, str(HERE.parents[1]))
    from research_lab.campaign import preflight
    assert preflight({'id': 'qk-scale'}, SPEC, setup)['passed']
    timing = json.loads((out/'timing.json').read_text())
    assert timing['setup'] == signature
    times = benchmark(timing['rows'])
    held = previous.data(cache, baseline)
    fits = {n: audit_fit(out, base, n, held, evidence, signature) for n in NAMES}
    answer = decision(fits)
    print('Timings', times)
    print('Decisions', answer)
    write(out/'verified.json', dict(setup=signature, verifier=digest(Path(__file__)),
                                    fits=fits, benchmark=times, **answer))


if __name__ == '__main__':
    verify(*map(Path, sys.argv[1:]))
