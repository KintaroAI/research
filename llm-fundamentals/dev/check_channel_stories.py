"""F166. Independently reload on the original GPU, then pair the two starts on CPU.

The retained model supports a fresh final score. Earlier validation points and
elapsed training times can only be checked against the recorded schedule.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import channel_reference
from channel_model import Reader
from check_channel_cost import counts
from crossed_graph import digest, flat, write
from normalized_cost import signature


HERE = Path(__file__).resolve().parent
WIDTHS = (1024, 2048)
SEEDS = (1461, 1462)
ORDER = ('Cycle', 'Dense', 'Butterfly', 'Fixed')
JOBS = [(a, s) for s in SEEDS for a in (ORDER if s == 1461 else ORDER[::-1])]
STEPS = (0, 500, 1000, *range(2000, 20001, 2000))
B, T = 4, 512
TARGETS = {'validation': 131072, 'report': 1048576}
TOL = 1e-5


def read(path):
    return json.loads(path.read_text())


def sources():
    names = ('check_channel_stories', 'check_channel_cost', 'channel_reference',
             'channel_model', 'channel_stories', 'check_story_depth', 'crossed_graph',
             'normalized_cost', 'story_corpus')
    return {n: digest(HERE/(n+'.py')) for n in names}


def identity(out, cache, prior):
    from channel_stories import admitted
    info = read(out/'setup.json')
    admitted(info, cache, prior)
    return info, dict(setup=digest(out/'setup.json'), source=sources(),
                      manifest=digest(cache/'manifest.json'), prior=digest(prior/'verified.json'))


def schedules():
    """Rebuild the scalar schedule in Python and all draws on CPU."""
    rates = [(.0003*min(1., n/1000) if n <= 14000 else
              .00003+.000135*(1+math.cos(math.pi*(n-14000)/6000)))
             for n in range(1, 20001)]
    draws = {}
    for seed in SEEDS:
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(3200000, generator=generator)[:80000].view(20000, B)
        assert indices.unique().numel() == 80000 and 0 <= indices.min() <= indices.max() < 3200000
        draws[seed] = signature(indices)
    return draws, sha256(np.asarray(rates, dtype='<f4')).hexdigest()


def shifted(raw, targets):
    """A row starting at i predicts bytes i+1 through i+512 without a reset."""
    assert raw.dtype == np.uint8 and len(raw) >= targets+1 and targets % (B*T) == 0
    x = torch.tensor(raw[:targets], dtype=torch.long).view(-1, T)
    y = torch.tensor(raw[1:targets+1], dtype=torch.long).view(-1, T)
    assert torch.equal(x.flatten()[1:], y.flatten()[:-1])
    return x, y


def open_inputs(cache, bigram):
    """Rebuild the three open F146 streams in order, then check 512-byte overlap."""
    from check_story_depth import SPLITS, rebuild, transitions
    manifest = read(cache/'manifest.json')
    assert manifest['code'] == digest(HERE/'story_corpus.py')
    seen, shards, reserved, data, pairs = set(), {}, set(), {}, {}
    for split, (rows, files) in SPLITS.items():
        meta = rebuild(seen, shards, rows, files)
        assert meta == manifest[split], split
        raw = np.memmap(cache/(split+'.bin'), mode='r', dtype='u1')
        assert len(raw) == meta['nbytes'] and sha256(raw).hexdigest() == meta['sha']
        if split in ('report', 'train'):
            pairs[split] = transitions(raw)
        targets = np.asarray(raw[1:]).reshape(-1, T)
        assert reserved.isdisjoint(y.tobytes() for y in targets), split
        if split in TARGETS:
            reserved.update(y.tobytes() for y in targets)
            data[split] = shifted(raw, TARGETS[split])
        else:
            assert split == 'train' and len(targets) == 3200000
    assert shards == manifest['shards'] and set(data) == set(TARGETS)
    # The inherited control uses the entire F146 report stream.
    smoothed = pairs['train']+.5
    bits = np.log2(smoothed.sum(1, keepdims=True))-np.log2(smoothed)
    assert abs((bits*pairs['report']).sum()/pairs['report'].sum()-bigram) < 1e-10
    return data


def check_score(stats, n):
    assert type(stats['bpb']) in (int, float) and 0 < stats['bpb'] < math.inf
    assert type(stats['accuracy']) in (int, float)
    assert 0 <= stats['accuracy'] <= 1 and float(stats['accuracy']*n).is_integer()


def check_history(row, bigram):
    """Find the first actionable failure, retaining incomplete numerical attempts."""
    history, step, status = row['history'], row['step'], row['status']
    assert status in ('complete', 'regression', 'bigram', 'timeout', 'nonfinite')
    assert type(step) is int and step in STEPS
    points = [s for s in STEPS if s <= step]
    observed = [p['step'] for p in history]
    # Nonfinite chunks stop before recording a validation measurement.
    assert observed == (points[:-1] if status == 'nonfinite' else points)
    best, consecutive, seconds = math.inf, 0, -1
    reason = None
    for point in history:
        assert reason is None, 'continued after stop'
        s = point['step']
        check_score(point, TARGETS['validation'])
        assert type(s) is int and type(point['seconds']) in (int, float)
        assert seconds < point['seconds'] < math.inf
        seconds = point['seconds']
        if s == 0:
            assert seconds == 0
        value = point['bpb']
        consecutive = consecutive+1 if s > 2000 and value > best+.5 else 0
        best = min(best, value)
        if s == 6000 and value > bigram:
            reason = 'bigram'
        elif consecutive == 2:
            reason = 'regression'
    if reason:
        assert status == reason and step == history[-1]['step']
    elif status == 'complete':
        assert step == 20000
    else:
        assert status == 'nonfinite' or (status == 'timeout' and step < 20000)
    assert (row['report'] is not None) == (status == 'complete')
    if status == 'complete':
        check_score(row['report'], TARGETS['report'])
        pos = row['report']['position']
        assert len(pos) == T and all(math.isfinite(v) and v >= 0 for v in pos)
        assert abs(sum(pos)/T-row['report']['bpb']) <= TOL


def check_meter(meter, row):
    assert meter.shape == (row['step'], 2) and meter.dtype == np.float32
    finite = np.isfinite(meter)
    if row['status'] != 'nonfinite':
        assert finite.all() and (meter >= 0).all()
    elif row['history']:
        assert finite[:row['history'][-1]['step']].all()
    return int((~finite).sum())


def check_record(row, info, setup, width, arm, seed, draws, rates):
    assert row['setup'] == setup and row['device'] == info['devices'][str(width)]
    assert all(type(row[k]) is int for k in ('seed', 'width', 'parameters'))
    assert (row['arm'], row['seed'], row['width']) == (arm, seed, width)
    assert row['draws'] == draws[seed] and row['rates'] == rates
    assert row['parameters'] == counts(width, arm)['parameters']
    check_history(row, info['bigram'])


def compare(actual, saved, split):
    check_score(actual, TARGETS[split])
    assert saved['accuracy'] == actual['accuracy'], split
    gaps = [abs(saved['bpb']-actual['bpb'])]
    if split == 'report':
        assert len(actual['position']) == T and all(v >= 0 for v in actual['position'])
        assert abs(sum(actual['position'])/T-actual['bpb']) <= TOL
        gaps.extend(abs(a-b) for a, b in zip(actual['position'], saved['position'], strict=True))
    assert all(math.isfinite(g) and g <= TOL for g in gaps), (split, max(gaps))
    return max(gaps)


def log_scores(logits, targets):
    logp = torch.log_softmax(logits.double(), dim=-1)
    bits = -logp.gather(-1, targets[..., None]).squeeze(-1)/math.log(2)
    return bits, logits.argmax(-1).eq(targets)


@torch.no_grad()
def evaluate(model, held, split):
    x, y = held
    assert x.shape == y.shape == (TARGETS[split]//T, T)
    losses, hits = [], []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for batch, target in zip(x.split(B), y.split(B), strict=True):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(batch)
            assert logits.dtype == torch.bfloat16
            bits, correct = log_scores(logits, target)
            assert bits.dtype == torch.float64
            losses.append(bits)
            hits.append(correct.sum())
    bits = torch.cat(losses).cpu()
    assert bits.shape == y.shape and torch.isfinite(bits).all()
    stats = dict(bpb=bits.mean().item(), accuracy=torch.stack(hits).sum().item()/bits.numel())
    if split == 'report':
        stats['position'] = bits.mean(0).tolist()
    return stats


@torch.no_grad()
def direct_check(model, x):
    prefix = x[:1, :16].cpu()
    model.double()
    expected = channel_reference.logits(model, prefix)
    error = (model(prefix)-expected).abs().max().item()
    assert error < 1e-7, error
    model.float()
    return error


def artifacts(folder, label, row):
    path = folder/(label+'.pt')
    meter = folder/(label+'.npy')
    assert digest(path) == row['checkpoint'] and digest(meter) == row['meter'], label
    return path, check_meter(np.load(meter, allow_pickle=False), row)


@torch.no_grad()
def reload_fit(path, row, data, bad_meter):
    """Recreate the initial CPU model before replacing every tensor with saved values."""
    torch.manual_seed(row['seed'])
    model = Reader(row['arm'], row['width']).eval()
    assert signature(flat(model)) == row['initial']
    assert sum(p.numel() for p in model.parameters()) == row['parameters']
    embed = signature(model.embed.weight)
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert all(p.dtype == torch.float32 for p in state.values())
    model.load_state_dict(state, strict=True)
    del state
    finite = all(torch.isfinite(p).all() for p in model.parameters())
    checked = dict(embed=embed, bad_meter=bad_meter, finite=finite, fp64=None,
                   validation=None, report=None, max_gap=None)
    if row['status'] == 'nonfinite':
        if finite and not bad_meter:
            # A nonfinite validation prediction alone can trigger this stop.
            model.cuda()
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
                assert any(not torch.isfinite(model(batch)).all()
                           for batch in data['validation'][0].split(B))
        return checked
    assert finite and not bad_meter
    if row['step']:
        assert signature(flat(model)) != row['initial']
    checked['fp64'] = direct_check(model, data['validation'][0])
    model.cuda()
    val = evaluate(model, data['validation'], 'validation')
    gap = compare(val, row['history'][-1], 'validation')
    checked.update(validation=val, max_gap=gap)
    if row['status'] == 'complete':
        final = evaluate(model, data['report'], 'report')
        gap = max(gap, compare(final, row['report'], 'report'))
        checked.update(report=final, max_gap=gap)
    return checked


def records(folder, width, info, setup):
    """Interrupted campaigns may end on a prefix of the preregistered job order."""
    draws, rates = schedules()
    assert info['rates'] == rates and info['draws'] == {str(k): v for k, v in draws.items()}
    starts = {r['arm']: r['initial'] for r in info['checks'][str(width)]['rows']}
    ended = False
    for arm, seed in JOBS:
        label = f'{arm}-{seed}'
        path = folder/(label+'.json')
        if not path.exists():
            ended = True
            continue
        assert not ended, 'missing intermediate fit or training resumed after the time limit'
        row = read(path)
        check_record(row, info, setup, width, arm, seed, draws, rates)
        if seed == SEEDS[0]:
            assert row['initial'] == starts[arm]
        checkpoint, bad_meter = artifacts(folder, label, row)
        yield label, row, digest(path), checkpoint, bad_meter
        ended = row['status'] == 'timeout'


def paired_starts(fits):
    for seed in SEEDS:
        assert len({v['embed'] for k, v in fits.items() if k.endswith(f'-{seed}')}) <= 1
        if f'Cycle-{seed}' in fits and f'Fixed-{seed}' in fits:
            assert fits[f'Cycle-{seed}']['initial'] == fits[f'Fixed-{seed}']['initial']


def verify(out, cache, prior, width):
    from normalized_cost import device
    assert width in WIDTHS
    info, ident = identity(out, cache, prior)
    gpu = info['devices'][str(width)]
    assert device(gpu['name']) == gpu
    folder = out/str(width)
    data = {k: (x.cuda(), y.cuda()) for k, (x, y) in open_inputs(cache, info['bigram']).items()}
    fits = {}
    for label, row, record, checkpoint, bad_meter in records(folder, width, info, ident['setup']):
        checked = reload_fit(checkpoint, row, data, bad_meter)
        fits[label] = dict(record=record, checkpoint=row['checkpoint'], meter=row['meter'],
                           initial=row['initial'], **checked)
        print(width, label, row['status'], 'FP64', checked['fp64'], 'score error', checked['max_gap'])
    assert fits and ident['source'] == sources() and digest(out/'setup.json') == ident['setup']
    paired_starts(fits)
    write(folder/'verified.json', dict(**ident, width=width, device=gpu, fits=fits))


def compare_fits(fits, left, right, limit, eligible):
    """Positive gaps mean that the left model used more bits per target."""
    gaps, within = [], []
    for seed in SEEDS:
        a, b = (fits.get(f'{arm}-{seed}', {}).get('report') for arm in (left, right))
        gaps.append(a['bpb']-b['bpb'] if a and b else None)
        if a and b:
            within.append(a['bpb'] <= b['bpb']+limit)
    verdict = 'descriptive'
    if eligible and len(within) == 2:
        verdict = 'pass' if all(within) else 'fail' if not any(within) else 'inconclusive'
    return dict(left=left, right=right, limit=limit, seeds=list(SEEDS), gaps=gaps, verdict=verdict)


def summarize(width, device, fits):
    """Compare same-device fits within seed. Never extrapolate times or compare across GPUs."""
    assert width in WIDTHS
    missing = [f'{a}-{s}' for a, s in JOBS if f'{a}-{s}' not in fits]
    complete = not missing and all(f['status'] == 'complete' for f in fits.values())
    dense = {s: fits.get(f'Dense-{s}') for s in SEEDS}
    dense_ok = all(f is not None and f['status'] == 'complete' and f['report']['bpb'] < 1.5
                   for f in dense.values())
    for fit in fits.values():
        clock = dense[fit['seed']]
        history = fit['history']
        fit['crossings'] = {str(mark): next((p for p in history if p['bpb'] <= mark), None)
                            for mark in (1.5, 1.2)}
        fit['at_dense'] = None
        if clock and clock['status'] == 'complete':
            fit['at_dense'] = next((p for p in reversed(history) if p['seconds'] <= clock['seconds']), None)
    # Clocks exclude setup and evaluation. A numerical stop loses the last attempted chunk.
    measured_seconds = sum(f['seconds'] for f in fits.values())
    eligible = complete and dense_ok and measured_seconds <= 65*60
    comparisons = {arm: compare_fits(fits, arm, 'Dense', .05, eligible)
                   for arm in ('Cycle', 'Butterfly', 'Fixed')}
    comparisons['Cycle-Fixed'] = compare_fits(fits, 'Cycle', 'Fixed', -.01, eligible)
    return dict(width=width, device=device, complete=complete, missing=missing,
                dense_ok=dense_ok, verdict=comparisons['Cycle']['verdict'],
                contrasts=comparisons, fits=fits,
                training_seconds=measured_seconds,
                timing_complete=all(f['status'] != 'nonfinite' for f in fits.values()))


def checked_fit(row, verified, record, bad_meter):
    assert verified['record'] == record and verified['bad_meter'] == bad_meter
    assert all(verified[k] == row[k] for k in ('checkpoint', 'meter', 'initial'))
    if row['status'] == 'nonfinite':
        assert verified['report'] is None and verified['validation'] is None
    else:
        assert 0 <= verified['fp64'] < 1e-7 and verified['finite']
        gap = compare(verified['validation'], row['history'][-1], 'validation')
        if row['status'] == 'complete':
            gap = max(gap, compare(verified['report'], row['report'], 'report'))
        else:
            assert verified['report'] is None
        assert gap == verified['max_gap']
    keys = ('arm', 'seed', 'width', 'status', 'step', 'history', 'parameters', 'draws', 'rates')
    seconds = row['history'][-1]['seconds'] if row['history'] else 0
    return dict(**{k: row[k] for k in keys}, seconds=seconds, targets=B*T*row['step'], **verified)


def report(out, cache, prior):
    info, ident = identity(out, cache, prior)
    widths, verifications = {}, {}
    for width in WIDTHS:
        key = str(width)
        folder = out/key
        signed = read(folder/'verified.json')
        assert all(signed[k] == v for k, v in ident.items())
        assert signed['width'] == width and signed['device'] == info['devices'][key]
        fits = {label: checked_fit(row, signed['fits'][label], record, bad_meter)
                for label, row, record, _, bad_meter in records(folder, width, info, ident['setup'])}
        assert fits and fits.keys() == signed['fits'].keys()
        paired_starts(fits)
        widths[key] = summarize(width, signed['device'], fits)
        verifications[key] = digest(folder/'verified.json')
        print(width, 'Dense control', widths[key]['dense_ok'], widths[key]['contrasts'])
    result = dict(**ident, verifications=verifications, bigram=info['bigram'],
                  held_targets=TARGETS, widths=widths)
    write(out/'verified.json', result)
    return result


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F166 requires Python assertions enabled')
    torch.set_num_threads(2)
    paths = [Path(s) for s in sys.argv[2:5]]
    if sys.argv[1] == 'report':
        report(*paths)
    else:
        assert sys.argv[1] == 'verify'
        verify(*paths, int(sys.argv[5]))
