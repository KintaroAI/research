"""F148 self-review. Rebuild held tensors and re-evaluate every saved checkpoint."""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import check_story_depth as audit
from crossed_graph import digest, write

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00136-rate-check.json'
CHECKS = [0, 500, 1200, 3000, 6000, 7700, 10000, 12000, 15400, 20000]
NAMES = ('graph-high', 'eager-high', 'eager-low', 'graph-low')


def decision(info):
    best = math.inf
    first = None
    maximum = late = 0.
    for row in info['validation']:
        score, n = row['bpb'], row['step']
        delta = score-best
        if n >= 6000:
            late = max(late, delta)
        if best <= 1.5:
            maximum = max(maximum, delta)
            if first is None and score >= best + .50:
                first = n
        best = min(best, score)
    if 'stop' in info and best <= 1.5 and first is None:
        first = info['stop']['step']
    usable = ('stop' not in info and late <= .10+1e-12 and info['report']['bpb'] <= 1.5
              and info['validation'][-1]['bpb'] <= 1.5)
    return dict(usable=usable, collapse=(first is not None) if best <= 1.5 else None,
                first_collapse=first, max_increase_after_milestone=maximum if best <= 1.5 else None,
                max_increase_from_6000=late, best=best, end_minus_best=info['validation'][-1]['bpb']-best)


def conclude(fits):
    high = [fits[name] for name in NAMES[:2]]
    low = [fits[name] for name in NAMES[2:]]
    matched = all(r['usable'] for r in low)
    delta = None
    if all(r['report'] for r in low):
        delta = low[1]['report']['bpb'] - low[0]['report']['bpb']
    return dict(low_graph_minus_eager=delta, trial=matched and abs(delta) <= .05+1e-12,
                rate_implicated=matched and all(r['collapse'] for r in high))


def data(cache, setup):
    manifest = json.loads((cache/'manifest.json').read_text())
    assert manifest == setup['cache']
    held = {}
    for name, rows in [('train', 800000), ('validation', 256), ('report', 4096)]:
        raw = np.memmap(cache/(name+'.bin'), 'u1', mode='r')
        assert len(raw) == rows*2048+1 and sha256(raw).hexdigest() == manifest[name]['sha']
        if name != 'train':
            held[name] = tuple(torch.tensor(v.reshape(rows, 2048), dtype=torch.long, device='cuda')
                               for v in (raw[:-1], raw[1:]))
    return held


@torch.no_grad()
def scales(model, inputs):
    # Recover the first projected activations from an ordinary forward call.
    projected = []
    hook = model.layers[0].qkv.register_forward_hook(lambda module, arg, value: projected.append(value))
    try:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            model(inputs[:8])
    finally:
        hook.remove()

    def rms(value):
        components = value.double().unflatten(-1, (4, 3, 64)).unbind(-2)
        return [(x.norm()/math.sqrt(x.numel())).item() for x in components]
    return rms(projected[0]), [rms(layer.qkv.weight) for layer in model.layers]


def check_pair(row):
    values = np.asarray(row['values'])
    assert values.shape == (8, 2, 2) and np.isfinite(values).all()
    assert row['shift'] > 0 and row['relative'] >= 0
    assert row['loss'] == np.abs(values[:, 0, 0]-values[:, 1, 0]).max()


def audit_one(out, name, held, evidence, signature):
    info = json.loads((out/(name+'.json')).read_text())
    assert (info['name'], info['setup'], info['seed']) == (name, signature, 1461)
    assert info['initial'] == evidence['initial'] and info['draws'] == evidence['draws']
    peak = .0003 if name.endswith('low') else .0015
    lr = (peak*np.minimum(1., np.arange(1, 20001)/1000)).astype('f4')
    assert info['lr_sha'] == sha256(lr).hexdigest()
    n = len(info['trace'])
    points = info['validation']
    stop = info.get('stop')
    if stop:
        assert stop['step'] in (n, n+100) and 'nonfinite' in stop['reason']
        if stop['step'] == n+100:
            failed = torch.load(out/f'{name}-nonfinite.pt', weights_only=True)
            assert not all(torch.isfinite(v).all() for v in failed.values())
    else:
        assert n == 20000
    assert n % 100 == 0
    expected = [k for k in CHECKS if k <= n]
    if stop and stop['reason'] == 'nonfinite validation or projection':
        expected.pop()
    assert [v['step'] for v in points] == expected
    trace = np.asarray(info['trace']).reshape(n, 2)
    assert np.isfinite(trace).all() and (trace >= 0).all()
    weights = np.asarray(info['weight_rms'])
    assert weights.shape == (n//100+1, 4, 3) and np.isfinite(weights).all()
    for row in points:
        path = out/f"{name}-{row['step']}.pt"
        assert digest(path) == row['sha']
        model = audit.load_model(path, 'Dense')
        if row['step'] == 0:
            state = torch.cat([p.detach().flatten() for p in model.parameters()])
            assert sha256(state.numpy()).hexdigest() == evidence['initial']
        model.cuda()
        audit.score(model, held['validation'], row)
        activation, parameters = scales(model, held['validation'][0])
        np.testing.assert_allclose(activation, row['first_rms'], rtol=2e-6)
        np.testing.assert_allclose(parameters, weights[row['step']//100], rtol=2e-6)
    if not stop:
        audit.score(model, held['report'], info['report'])
    result = decision(info)
    means = trace.reshape(-1, 100, 2).mean(1)
    maximum = {}
    if n:
        j = int(means[:, 1].argmax())
        maximum = dict(peak_100_step_grad=float(means[j, 1]), peak_ending=100*(j+1))
    print(name, 'report', info.get('report'), result, maximum)
    return dict(**result, **maximum, updates=n, stop=stop, report=info.get('report'),
                validation=points, record_sha=digest(out/f'{name}.json'))


@torch.no_grad()
def verify(mode, out, cache):
    assert mode in ('pilot', 'verify')
    assert torch.cuda.device_count() == 1 and '3090' in torch.cuda.get_device_name()
    setup = out/'setup.json'
    evidence = json.loads(setup.read_text())
    signature = digest(setup)
    assert evidence['gpu'] == torch.cuda.get_device_name() and evidence['torch'] == torch.__version__
    for name, sha in evidence['source'].items():
        assert sha == digest(HERE/f'{name}.py')
    assert evidence['draws'] == audit.draw_sha(1461)
    assert len(evidence['pairs']) == 2
    for row in evidence['pairs'].values():
        check_pair(row)
    held = data(cache, evidence)
    assert digest(out/'pilot.pt') == evidence['pilot']['sha']
    pilot = audit.load_model(out/'pilot.pt', 'Dense').cuda()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        scores, _ = audit.score(pilot, held['validation'], evidence['pilot']['valid'])
    observed = [v['value'] for v in evidence['observations'] if v['metric'] == 'bits per byte']
    np.testing.assert_allclose(observed, [scores['bpb']], rtol=0, atol=1e-9)
    sys.path.insert(0, str(HERE.parents[1]))
    from research_lab.campaign import preflight
    gates = preflight({'id': 'rate-check'}, SPEC, setup)
    source = {name: digest(HERE/(name+'.py')) for name in (
        'rate_check_verify', 'check_story_depth', 'verify_crossed')}
    print('Pilot score', scores, 'prerequisites', gates['passed'])
    if mode == 'pilot':
        write(out/'pilot-audit.json', dict(setup=signature, scores=scores, passed=gates['passed'],
                                          source=source, checks=gates['checks']))
    else:
        assert gates['passed']
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            fits = {name: audit_one(out, name, held, evidence, signature) for name in NAMES}
        conclusion = conclude(fits)
        print('Decision', conclusion)
        write(out/'verified.json', dict(setup=signature, fits=fits, source=source, **conclusion))


if __name__ == '__main__':
    verify(sys.argv[1], *map(Path, sys.argv[2:]))
