"""F169. Reload on the original device, then compare the paired final scores."""
from pathlib import Path
import sys
from unittest.mock import patch

import torch

import channel_group_reference as oracle
import channel_groups as study
import check_channel_stories as audit
from crossed_graph import digest, write
from normalized_cost import device

JOBS = (('Cycle256', 1461), ('Layer256', 1461), ('Layer256', 1462), ('Cycle256', 1462))
WIDTHS = (1024, 2048)
read = audit.read


def identity(paths):
    out, cache, prior, full, budget = paths
    info = read(out/'setup.json')
    study.admitted(info, cache, prior, full, budget)
    old = read(full/'verified.json')
    compact = read(budget/'verified.json')
    assert compact['prior'] == digest(full/'verified.json')
    assert all(old['widths'][w]['fits'] == compact['widths'][w]['wide_fits'] for w in ('1024', '2048'))
    return info, dict(setup=digest(out/'setup.json'), verifier=digest(Path(__file__)),
                      base=audit.sources(), prior=digest(full/'verified.json'), budget=digest(budget/'verified.json'))


def records(out, info, setup, width):
    draws, rates = audit.schedules()
    assert rates == info['rates'] and info['draws'] == {str(k): v for k, v in draws.items()}
    hashes = info['checks'][str(width)]['rows'][0]['starts']
    folder = out/str(width)
    ended = False
    for arm, seed in JOBS:
        label = f'{arm}-{seed}'
        path = folder/(label+'.json')
        if not path.exists():
            ended = True
            continue
        assert not ended
        row = read(path)
        assert (row['arm'], row['width'], row['seed']) == (arm, width, seed)
        assert row['setup'] == setup and row['device'] == info['devices'][str(width)]
        assert row['rates'] == rates and row['draws'] == draws[seed] and row['initial'] == hashes[str(seed)]
        assert row['parameters'] == (4*12*256+274)*width
        audit.check_history(row, info['bigram'])
        checkpoint, bad = audit.artifacts(folder, label, row)
        yield label, row, digest(path), checkpoint, bad
        ended = row['status'] == 'timeout'


def signed_fit(row, record, checked):
    """Retain all three identities required by F166's report reader."""
    return dict(record=record, checkpoint=row['checkpoint'], meter=row['meter'],
                initial=row['initial'], **checked)


def verify(paths, width):
    out, cache, *_ = paths
    info, ident = identity(paths)
    gpu = info['devices'][str(width)]
    assert device(gpu['name']) == gpu
    data = {k: (x.cuda(), y.cuda()) for k, (x, y) in audit.open_inputs(cache, info['bigram']).items()}
    fits = {}
    for label, row, record, path, bad in records(out, info, ident['setup'], width):
        def fp64(model, x):
            result = oracle.check(model, x[:1, :16].cpu())
            assert result['error'] < 1e-7 and result['reach'] == width//128
            return result['error']

        with patch.object(audit, 'Reader', study.Reader), patch.object(audit, 'direct_check', fp64):
            checked = audit.reload_fit(path, row, data, bad)
        fits[label] = signed_fit(row, record, checked)
        print(width, label, row['status'], 'FP64', checked['fp64'], 'score error', checked['max_gap'])
    assert fits and ident['setup'] == digest(out/'setup.json')
    write(out/str(width)/'verified.json', dict(**ident, width=width, device=gpu, fits=fits))


def verdict(values):
    if len(values) != 2 or None in values:
        return 'descriptive'
    return 'pass' if all(values) else 'fail' if not any(values) else 'inconclusive'


def compare(width, wide, compact, fits):
    matches = []
    for seed in (1461, 1462):
        def get(source, arm):
            fit = source.get(f'{arm}-{seed}')
            if not fit or fit['status'] != 'complete':
                return None
            assert fit['step'] == 20000 and fit['targets'] == 40960000
            return fit
        left, right = get(fits, 'Cycle256'), get(fits, 'Layer256')
        dense, cycle, butterfly = (get(wide, name) for name in ('Dense', 'Cycle', 'Butterfly'))
        small = get(compact, 'Dense512' if width == 1024 else 'Dense768')
        if not all((left, right, dense, cycle, butterfly, small)):
            continue
        assert left['initial'] == right['initial']
        assert left['parameters'] == right['parameters']
        if width == 1024:
            assert butterfly['parameters'] == left['parameters']
        group = (left, right, dense, cycle, butterfly, small)
        assert all(len({s[k] for s in group}) == 1 for k in ('draws', 'rates'))
        a, b, d, c, f, n = [s['report']['bpb'] for s in group]
        matches.append(dict(seed=seed, original_gap=c-d, new_gap=a-d,
                            fraction_recovered=(c-a)/(c-d) if c > d else None,
                            half=a <= (c+d)/2 if c > d else None, within=a <= d+.05,
                            layer_gap=b-a, layer=b <= a-.01, butterfly_gap=a-f,
                            compact_gap=a-n, dense_speed=dense['seconds']/left['seconds'],
                            layer_speed=left['seconds']/right['seconds']))
    totals = {k: verdict([m[k] for m in matches]) for k in ('half', 'within', 'layer')}
    return dict(matches=matches, **totals)


def report(paths):
    out, _, _, full, budget = paths
    info, ident = identity(paths)
    widths = {}
    for width in WIDTHS:
        key = str(width)
        path = out/key/'verified.json'
        signed = read(path)
        assert all(signed[k] == v for k, v in ident.items())
        assert signed['width'] == width and signed['device'] == info['devices'][key]
        fits = {label: audit.checked_fit(row, signed['fits'][label], record, bad)
                for label, row, record, _, bad in records(out, info, ident['setup'], width)}
        assert fits.keys() == signed['fits'].keys() and fits
        assert sum(v['seconds'] for v in fits.values()) <= study.BUDGET
        wide = read(full/'verified.json')['widths'][key]['fits']
        compact = read(budget/'verified.json')['widths'][key]['fits']
        result = compare(width, wide, compact, fits)
        print(width, result)
        widths[key] = dict(fits=fits, wide=wide, compact=compact, result=result,
                           verified=digest(path), device=signed['device'])
    write(out/'verified.json', dict(**ident, widths=widths, verdict=widths['1024']['result']['half']))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F169 requires Python assertions enabled')
    paths = tuple(Path(s) for s in sys.argv[2:7])
    if sys.argv[1] == 'report':
        report(paths)
    else:
        assert sys.argv[1] == 'verify'
        verify(paths, int(sys.argv[7]))
