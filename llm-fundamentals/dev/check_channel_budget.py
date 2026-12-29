"""F167. Audit compact Dense checkpoints and pair them with verified F166 fits."""
from pathlib import Path
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import channel_budget as train
import check_channel_stories as old
from crossed_graph import digest, flat, write
from normalized_cost import device, signature


COMPACT = {1024: (384, 512), 2048: (512, 768, 1024)}
PAIRS = {1024: (('Cycle', 384), ('Fixed', 384), ('Butterfly', 512)),
         2048: (('Cycle', 512), ('Fixed', 512), ('Butterfly', 768), ('Cycle', 1024))}
PRIMARY = 'Cycle2048-Dense512'


def identity(out, cache, cost, full):
    """Check both admissions. Each card may finish before the other card does."""
    info = old.read(out/'setup.json')
    train.admitted(info, cache, cost, full)
    origin, ident = old.identity(full, cache, cost)
    assert all(info[k] == origin[k] for k in ('devices', 'bigram', 'rates', 'draws'))
    assert info['setup166'] == ident['setup']
    return info, dict(setup=digest(out/'setup.json'), f166=ident,
                      source=digest(Path(train.__file__)), verifier=digest(Path(__file__)))


def prior_results(full, wide, ident, info):
    """Repeat the CPU half of F166 verification for this GPU alone."""
    key = str(wide)
    folder = full/key
    signed = old.read(folder/'verified.json')
    assert all(signed[k] == v for k, v in ident.items())
    assert signed['width'] == wide and signed['device'] == info['devices'][key]
    fits = {label: old.checked_fit(row, signed['fits'][label], record, bad)
            for label, row, record, _, bad in old.records(folder, wide, info, ident['setup'])}
    assert fits and fits.keys() == signed['fits'].keys()
    old.paired_starts(fits)
    return old.summarize(wide, signed['device'], fits)


def parameters(width):
    return 48*width**2+274*width


def initial_hash(width, seed):
    """Recreate the F165 initialization with no Reader, modules, or global RNG."""
    rng = torch.Generator().manual_seed(seed)
    embed = torch.randn(256, width, generator=rng)  # nn.Embedding's default draw.
    embed.normal_(std=.03, generator=rng)
    norm = [torch.ones(width), torch.zeros(width)]
    pieces = [embed]
    for _ in range(4):
        pieces.extend(norm*2)
        for n, m in ((1, 3), (1, 1), (1, 4), (4, 1)):
            scale = (n*width)**-.5
            w = torch.empty(n*width, m*width)
            pieces.append(w.uniform_(-scale, scale, generator=rng))
    packed = torch.cat([p.flatten() for p in pieces+norm])
    assert packed.numel() == parameters(width)
    return signature(packed)


def jobs(wide):
    for seed, widths in zip(old.SEEDS, (COMPACT[wide], COMPACT[wide][::-1]), strict=True):
        for width in widths:
            yield width, seed


def check_record(row, info, setup, wide, width, seed, draws, rates):
    assert row['setup'] == setup and row['device'] == info['devices'][str(wide)]
    assert all(type(row[k]) is int for k in ('seed', 'width', 'parameters'))
    assert (row['arm'], row['seed'], row['width']) == ('Dense', seed, width)
    assert row['draws'] == draws[seed] and row['rates'] == rates
    assert row['parameters'] == parameters(width)
    old.check_history(row, info['bigram'])


def records(folder, wide, info, setup):
    draws, rates = old.schedules()
    assert digest(folder/'setup.json') == setup
    assert info['rates'] == rates and info['draws'] == {str(k): v for k, v in draws.items()}
    starts = {r['width']: r['reference']['initial'] for r in info['checks'][str(wide)]['rows']}
    ended = False
    for width, seed in jobs(wide):
        root, name = folder/str(width), f'Dense-{seed}'
        path = root/(name+'.json')
        if not path.exists():
            ended = True
            continue
        assert not ended, 'missing an earlier fit or continued after timeout'
        row = old.read(path)
        check_record(row, info, setup, wide, width, seed, draws, rates)
        assert row['initial'] == starts[width][str(seed)]
        checkpoint, bad = old.artifacts(root, name, row)
        yield f'Dense{width}-{seed}', row, digest(path), checkpoint, bad
        ended = row['status'] == 'timeout'


@torch.no_grad()
def reload_fit(path, row, data, bad):
    seed, width = row['seed'], row['width']
    assert row['initial'] == initial_hash(width, seed)
    torch.manual_seed(seed)
    model = train.Dense(width).eval()
    assert signature(flat(model)) == row['initial']
    embed = signature(model.embed.weight)
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert all(p.dtype == torch.float32 for p in state.values())
    model.load_state_dict(state, strict=True)
    del state
    finite = all(torch.isfinite(p).all() for p in model.parameters())
    checked = dict(embed=embed, bad_meter=bad, finite=finite, fp64=None,
                   validation=None, report=None, max_gap=None)
    if row['status'] == 'nonfinite':
        if finite and not bad:
            model.cuda()
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
                assert any(not torch.isfinite(model(x)).all()
                           for x in data['validation'][0].split(old.B))
        return checked
    assert finite and not bad
    if row['step']:
        assert signature(flat(model)) != row['initial']
    # F165's paired layout assumes powers of two. The Dense-only reference
    # computes straight FP64 projections and an explicit causal softmax.
    checked['fp64'] = train.reference(model, data['validation'][0][:1, :16].cpu())
    assert 0 <= checked['fp64'] < 1e-7
    model.cuda()
    val = old.evaluate(model, data['validation'], 'validation')
    gap = old.compare(val, row['history'][-1], 'validation')
    checked.update(validation=val, max_gap=gap)
    if row['status'] == 'complete':
        final = old.evaluate(model, data['report'], 'report')
        gap = max(gap, old.compare(final, row['report'], 'report'))
        checked.update(report=final, max_gap=gap)
    return checked


def verify(out, cache, cost, full, wide):
    assert wide in COMPACT
    info, ident = identity(out, cache, cost, full)
    key = str(wide)
    gpu = info['devices'][key]
    assert device(gpu['name']) == gpu
    prior_results(full, wide, ident['f166'], old.read(full/'setup.json'))
    prior = digest(full/key/'verified.json')
    folder = out/key
    data = {k: (x.cuda(), y.cuda()) for k, (x, y) in old.open_inputs(cache, info['bigram']).items()}
    fits = {}
    for label, row, record, checkpoint, bad in records(folder, wide, info, ident['setup']):
        checked = reload_fit(checkpoint, row, data, bad)
        fits[label] = dict(record=record, checkpoint=row['checkpoint'], meter=row['meter'],
                           initial=row['initial'], **checked)
        print(wide, label, row['status'], 'FP64', checked['fp64'], 'score error', checked['max_gap'])
    assert fits and digest(out/'setup.json') == ident['setup'] and old.sources() == ident['f166']['source']
    assert digest(Path(__file__)) == ident['verifier'] and digest(Path(train.__file__)) == ident['source']
    write(folder/'verified.json', dict(**ident, wide=wide, device=gpu, prior=prior, fits=fits))


def wins(left, right):
    """Apply both preregistered alternatives, with the right fit as denominator."""
    a, b = left['report']['bpb'], right['report']['bpb']
    x, y = left['seconds'], right['seconds']
    return dict(time=x <= .9*y and a <= b+.05,
                loss=a+.05 <= b and x <= 1.1*y)


def pair(seed, wide, dense):
    record = dict(seed=seed, wide_status='missing', dense_status='missing',
                  gap=None, accuracy_gap=None, wide_over_dense_seconds=None,
                  dense_over_wide_seconds=None, wide_wins=None, dense_wins=None)
    for side, fit in (('wide', wide), ('dense', dense)):
        if fit is None:
            continue
        assert fit['seed'] == seed
        record[side+'_status'] = fit['status']
        if fit['status'] == 'complete':
            record[side+'_seconds'] = fit['seconds']
            for k in ('bpb', 'accuracy'):
                record[side+'_'+k] = fit['report'][k]
    if record['wide_status'] == record['dense_status'] == 'complete':
        assert wide['draws'] == dense['draws'] and wide['rates'] == dense['rates']
        assert wide['targets'] == dense['targets'] == 40960000
        record.update(gap=record['wide_bpb']-record['dense_bpb'],
                      accuracy_gap=record['wide_accuracy']-record['dense_accuracy'],
                      wide_over_dense_seconds=wide['seconds']/dense['seconds'],
                      dense_over_wide_seconds=dense['seconds']/wide['seconds'],
                      wide_wins=wins(wide, dense), dense_wins=wins(dense, wide))
    return record


def compare(wide, arm, width, group):
    """Judge each pair on its two starts. Unrelated stopped arms remain visible."""
    wide_params = old.counts(wide, arm)['parameters']
    dense_params = parameters(width)
    kind = 'time' if width == 1024 else 'parameters'
    if kind == 'parameters':
        assert width == min(range(128, wide+1, 128), key=lambda d: abs(parameters(d)-wide_params))
    pairs = [pair(seed, group['wide_fits'].get(f'{arm}-{seed}'),
                  group['fits'].get(f'Dense{width}-{seed}')) for seed in old.SEEDS]
    complete = all(p['gap'] is not None for p in pairs)
    dense_ok = all(p.get('dense_bpb', 2.) < 1.5 for p in pairs)
    eligible = complete and dense_ok and group['budget_ok']
    verdict = 'descriptive'
    if eligible:
        left = all(any(p['wide_wins'].values()) for p in pairs)
        right = all(any(p['dense_wins'].values()) for p in pairs)
        assert not (left and right)
        verdict = 'wide' if left else 'compact' if right else 'tradeoff'
    return dict(wide=wide, arm=arm, dense=width, device=group['device'], kind=kind,
                wide_parameters=wide_params, dense_parameters=dense_params,
                wide_over_dense_parameters=wide_params/dense_params,
                dense_over_wide_parameters=dense_params/wide_params,
                pairs=pairs, complete=complete, dense_ok=dense_ok,
                eligible=eligible, verdict=verdict)


def summarize(wide, inherited, fits):
    assert inherited['width'] == wide
    missing = [f'Dense{w}-{s}' for w, s in jobs(wide) if f'Dense{w}-{s}' not in fits]
    for fit in fits.values():
        fit['crossings'] = {str(k): next((p for p in fit['history'] if p['bpb'] <= k), None)
                            for k in (1.5, 1.2)}
    seconds = sum(f['seconds'] for f in fits.values())
    budget_ok = seconds <= 25*60 and inherited['training_seconds'] <= 65*60
    complete = not missing and all(f['status'] == 'complete' for f in fits.values())
    return dict(device=inherited['device'], wide=wide, wide_fits=inherited['fits'], fits=fits,
                missing=missing, complete=complete, wide_complete=inherited['complete'],
                training_seconds=seconds, wide_training_seconds=inherited['training_seconds'],
                timing_complete=all(f['status'] != 'nonfinite' for f in fits.values()),
                wide_timing_complete=inherited['timing_complete'], budget_ok=budget_ok)


def report(out, cache, cost, full):
    info, ident = identity(out, cache, cost, full)
    origin = old.read(full/'setup.json')
    widths, inherited, comparisons, signed167, signed166 = {}, {}, {}, {}, {}
    for wide, cases in PAIRS.items():
        key = str(wide)
        folder = out/key
        inherited[key] = prior_results(full, wide, ident['f166'], origin)
        signed166[key] = digest(full/key/'verified.json')
        signed = old.read(folder/'verified.json')
        assert all(signed[k] == v for k, v in ident.items())
        assert signed['prior'] == signed166[key] and signed['device'] == info['devices'][key]
        assert signed['wide'] == wide
        fits = {label: old.checked_fit(row, signed['fits'][label], record, bad)
                for label, row, record, _, bad in records(folder, wide, info, ident['setup'])}
        assert fits and fits.keys() == signed['fits'].keys()
        widths[key] = summarize(wide, inherited[key], fits)
        signed167[key] = digest(folder/'verified.json')
        for arm, width in cases:
            label = f'{arm}{wide}-Dense{width}'
            comparisons[label] = compare(wide, arm, width, widths[key])
    # Require exactly the F166 aggregate reconstructed from its two signed width records.
    assert old.read(full/'verified.json') == dict(
        **ident['f166'], verifications=signed166, bigram=info['bigram'],
        held_targets=old.TARGETS, widths=inherited)
    assert len(comparisons) == 7
    result = dict(**ident, verifications=signed167, prior=digest(full/'verified.json'),
                  bigram=info['bigram'], held_targets=old.TARGETS, widths=widths,
                  comparisons=comparisons, primary=PRIMARY, verdict=comparisons[PRIMARY]['verdict'])
    write(out/'verified.json', result)
    for label, c in comparisons.items():
        print(label, c['verdict'], 'wide - compact bpb', [p['gap'] for p in c['pairs']],
              'wide / compact seconds', [p['wide_over_dense_seconds'] for p in c['pairs']])
    return result


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F167 requires Python assertions enabled')
    torch.set_num_threads(2)
    paths = [Path(s) for s in sys.argv[2:6]]
    if sys.argv[1] == 'report':
        report(*paths)
    else:
        assert sys.argv[1] == 'verify'
        verify(*paths, int(sys.argv[6]))
