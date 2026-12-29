"""F160. Frozen matched and unrelated summary interventions on F156 and F157."""
import math
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from crossed_graph import digest, write
import normalized_stories as training
from story_corpus import fingerprint
import summary_intervention as edit

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00148-summary-content.json'
TARGETS = 8388608
VALID = 524288
SHAPES = {156: (8, 2048), 157: (2, 8192)}
SEEDS = (1461, 1462)
BUDGET = 480
read = training.read


def assignment(t):
    """Permute the validation stream in 8k chunks once, then reuse it 16 times."""
    assert t in (2048, 8192)
    k = 8192//t
    order = np.random.default_rng(160).permutation(64)
    ids = np.tile((order[:, None]*k+np.arange(k)).ravel(), 16)
    assert ids.shape == (TARGETS//t,) and np.all(np.bincount(ids) == 16)
    assert not set(ids[:16384//t]) & set(range(16384//t))  # Pilot pairs are disjoint.
    return ids.astype('<i8')


def data(cache, manifest):
    raw = {}
    for key, count in (('validation', VALID), ('report', TARGETS)):
        a = np.fromfile(cache/(key+'.bin'), dtype='u1')
        assert fingerprint(a) == manifest[key]['sha'] and a.size == count+1 == manifest[key]['nbytes']
        raw[key] = torch.from_numpy(a).long()
    streams = {}
    for n, (_, t) in SHAPES.items():
        streams[n] = {}
        for k, a in raw.items():
            rows = a.unfold(0, t+1, t)
            x, y = rows[:, :-1].contiguous(), rows[:, 1:].contiguous()
            assert torch.equal(x.flatten(), a[:-1]) and torch.equal(y.flatten(), a[1:])
            streams[n][k] = (x, y)
        for column in (0, 1):
            validation = streams[n]['validation'][column]
            report = streams[n]['report'][column]
            hashes = {fingerprint(x.numpy()) for x in validation}
            assert hashes.isdisjoint(fingerprint(x.numpy()) for x in report)
        ids = assignment(t)
        assert len(ids) == len(report) and len(validation) == ids.max()+1
        positions = np.arange(0, TARGETS, t)
        permutation = np.random.default_rng(160).permutation(64)
        assert np.array_equal(ids*t, permutation[(positions//8192) % 64]*8192 + positions % 8192)
        streams[n]['ids'] = torch.from_numpy(ids)
    short, long = streams[156], streams[157]
    assert torch.equal(short['validation'][0][short['ids']].flatten(),
                       long['validation'][0][long['ids']].flatten())
    return streams


def upstream(n, root, manifest):
    setup = training.qualified(n, root)
    verified = read(root/'verified.json')
    assert verified['qualified'] and verified['setup_sha'] == digest(root/'setup.json')
    assert all(verified[k] == v for k, v in training.identities(n).items())
    assert setup['torch'] == torch.__version__ and setup['corpus']['overlaps'] == 0
    assert all(setup['corpus'][k] == manifest[k] for k in ('code', 'shards', 'report', 'validation', 'train'))
    if n == 157:
        assert setup['shape'] == list(SHAPES[n])
        with training.enable(157):
            assert all(setup[k] == v for k, v in training.long.identities().items())
    fits = {}
    for seed in SEEDS:
        for arm in ('Dense', 'Cross'):
            label = f'{arm}-{seed}'
            path = root/(label+'.json')
            row, fit = read(path), verified['fits'][label]
            assert row['arm'] == arm and row['seed'] == seed and row['source'] == setup['source']
            assert row['draw_sha'] == setup['draws'][str(seed)]
            assert verified['stable'][label] and training.rate.stable(row)
            assert fit['final']['step'] == row['final']['step'] == row['validation'][-1]['step'] == 100000
            assert fit['final']['bytes'] == 1638400000
            checkpoint = digest(root/(label+'-final.pt'))
            assert fit['final']['checkpoint_sha'] == checkpoint
            for section, score in (('final', row['final']), ('validation', row['validation'][-1])):
                assert abs(fit[section]['bpb'] - score['bpb']) < 2e-6
            entry = dict(checkpoint=checkpoint, record=digest(path), intact=fit['final']['bpb'],
                         validation=fit['validation']['bpb'])
            if arm == 'Cross':
                assert abs(fit['erased']['bpb']-row['final']['erased_bpb']) < 2e-6
                entry.update(erased=fit['erased']['bpb'], delta=fit['erased_delta'])
            fits[label] = entry
    return dict(setup=verified['setup_sha'], verified=digest(root/'verified.json'), fits=fits)


def inputs(cache, roots):
    spec = read(SPEC)
    assert spec['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    manifest = read(cache/'manifest.json')
    assert manifest['code'] == digest(HERE/'story_corpus.py')
    priors = {str(n): upstream(n, roots[n], manifest) for n in SHAPES}
    files = ('summary_content', 'summary_intervention', 'check_summary_content', 'verify_crossed')
    info = dict(spec_sha256=digest(SPEC), manifest=digest(cache/'manifest.json'),
                sources={f: digest(HERE/(f+'.py')) for f in files}, priors=priors,
                donor_sha={str(n): fingerprint(assignment(t)) for n, (_, t) in SHAPES.items()})
    return info, data(cache, manifest)


def device():
    assert torch.cuda.device_count() == 1
    name = torch.cuda.get_device_name()
    assert '3090' in name or '4090' in name
    return dict(name=name, uuid=str(torch.cuda.get_device_properties(0).uuid), torch=torch.__version__)


def jobs(info, roots):
    for n in SHAPES:
        for seed in SEEDS:
            label = f'Cross-{seed}'
            prior = info['priors'][str(n)]['fits'][label]
            with training.enable(n):
                model = training.audit.load_model(roots[n]/(label+'-final.pt'), 'Cross')
            assert type(model) is training.Reader and model.kind == 'tree' and not model.training
            assert all(len(layer.qkv._forward_hooks) == 1 for layer in model.layers)
            yield f'F{n}-{seed}', n, model.requires_grad_(False), prior


def validation(model, split, batch):
    x, y = split['validation']
    bank, loss = edit.validation(model, x.cuda(), y.cuda(), batch)
    ids = split['ids'].cuda()
    return bank, ids, loss


def observations(info):
    items = info['pilot']
    assert set(items) == {f'F{n}-{seed}' for n in SHAPES for seed in SEEDS}
    checks = list(items.values())
    obs = []
    def add(metric, group, value, count):
        obs.append(dict(metric=metric, group=group, value=value, count=count))

    differences = []
    for key, item in items.items():
        n, seed = key[1:].split('-')
        expected = info['priors'][n]['fits']['Cross-'+seed]['validation']
        assert math.isfinite(item['reference']) and math.isfinite(item['validation'])
        differences.append(abs(item['validation']-expected))
    add('errors', 'upstream fits', 0, sum(len(p['fits']) for p in info['priors'].values()))
    add('errors', 'split and assignment', 0, sum(len(assignment(t)) for _, t in SHAPES.values()))
    add('error', 'validation loss', max(differences), len(checks))
    add('errors', 'self and zero copy', sum(not p[k] for p in checks for k in ('self_copy', 'zero_copy')), 8)
    add('unchanged', 'edited donor', sum(p['changed'] <= 0 for p in checks), 4)
    add('errors', 'oracle and rotated', sum(p['readout_errors'] for p in checks), 4*2*16384)
    add('error', 'direct swapped logits', max(p['reference'] for p in checks), 4)
    keys = ('early', 'donor_prefix', 'recipient_prefix')
    add('errors', 'early and causal', sum(not p[k] for p in checks for k in keys), 12)
    add('errors', 'log partition', sum(p['partition_errors'] for p in checks), 4*3*16384)
    return obs


def admitted(info, expected):
    assert all(info[k] == v for k, v in expected.items())
    assert 0 < info['seconds'] < BUDGET and observations(info) == info['observations']
    spec = read(SPEC)
    rules = spec['input'] + spec['control'] + spec['measurement']
    obs = {(i['metric'], i['group']): i for i in info['observations']}
    assert len(obs) == len(rules) == len(info['observations'])
    for rule in rules:
        row = obs[rule['metric'], rule['group']]
        a, b = row['value'], rule['limit']
        assert math.isfinite(a) and row['count'] >= rule['min_count']
        assert {'<': a < b, '<=': a <= b, '==': a == b}[rule['op']], row


@torch.no_grad()
def setup(out, cache, roots, start):
    assert not (out/'setup.json').exists()
    expected, streams = inputs(cache, roots)
    info = dict(**expected, device=device(), pilot={})
    for name, n, model, prior in jobs(info, roots):
        batch, t = SHAPES[n]
        s = streams[n]
        x, y = s['validation']
        donor = x[s['ids'][:batch]]
        error = edit.reference(model, x[0], donor[0])
        model.cuda()
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
            bank, ids, loss = validation(model, s, batch)
            checks = edit.controls(model, x[:batch].cuda(), y[:batch].cuda(), donor.cuda(),
                                   edit.take(bank, ids[:batch]))
        info['pilot'][name] = dict(**checks, reference=error, validation=loss)
        print(name, t, 'validation delta', loss-prior['validation'], checks, 'FP64', error)
    info['observations'] = observations(info)
    info['seconds'] = time.perf_counter()-start
    write(out/'setup.json', info)
    print(info['observations'])
    admitted(info, expected)


@torch.no_grad()
def measure(model, split, batch, prior):
    model.cuda()
    nats, hits, early = [], [], []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        bank, ids, loss = validation(model, split, batch)
        assert abs(loss-prior['validation']) <= .0001
        x, y = (v.cuda() for v in split['report'])
        for i in range(0, len(x), batch):
            sl = slice(i, i+batch)
            a, b, errors = edit.measure(model, x[sl], y[sl], edit.take(bank, ids[sl]))
            nats.append(a)
            hits.append(b)
            early.append(errors)
    assert not torch.stack(early).sum()
    totals = torch.cat(nats, dim=1).cpu().numpy()
    count = torch.cat(hits, dim=1).cpu().numpy()
    assert totals.shape == count.shape == (3, TARGETS//128, 2) and np.isfinite(totals).all()
    assert np.all((count >= 0) & (count <= [16, 112]))
    return dict(nats=totals, hits=count.astype('u1'), ids=ids.cpu().numpy()), loss


@torch.no_grad()
def run(out, cache, roots, start):
    path = out/'measurement.json'
    assert not path.exists() and not any(out.glob('F1*.npz'))
    info = read(out/'setup.json')
    signal.setitimer(signal.ITIMER_REAL, max(.001, BUDGET-info['seconds']-(time.perf_counter()-start)))
    expected, streams = inputs(cache, roots)
    admitted(info, expected)
    assert device() == info['device']
    record = dict(setup=digest(out/'setup.json'), device=info['device'], fits={})
    for name, n, model, prior in jobs(info, roots):
        values, val = measure(model, streams[n], SHAPES[n][0], prior)
        archive = out/(name+'.npz')
        np.savez(archive, **values)
        losses = values['nats'].sum(axis=(1, 2))/TARGETS/math.log(2)
        gaps = (losses[0]-prior['intact'], losses[1]-prior['erased'], losses[1]-losses[0]-prior['delta'])
        record['fits'][name] = dict(archive=digest(archive), validation=val, bpb=losses.tolist(),
                                    archive_errors=list(map(float, gaps)))
        print(name, edit.CONDITIONS, losses, 'donor minus intact', losses[2]-losses[0])
        record['seconds'] = time.perf_counter()-start
        write(path, record)
        assert max(map(abs, gaps)) <= .0001, gaps


if __name__ == '__main__':
    def timeout(*_):
        raise TimeoutError('F160 combined eight minute execution budget exhausted')
    if not __debug__:
        raise RuntimeError('F160 requires Python assertions enabled')
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(BUDGET)
    started = time.perf_counter()
    output = Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    folders = {156: Path(sys.argv[4]), 157: Path(sys.argv[5])}
    {'setup': setup, 'run': run}[sys.argv[1]](output, Path(sys.argv[3]), folders, started)
