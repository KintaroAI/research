"""F168. Test use of earlier names in frozen full-attention readers."""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import channel_budget
import channel_model
import check_story_name as audit
import story_name
from crossed_graph import digest, write
from normalized_cost import device

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00156-channel-names.json'
COUNTS = (127, 127, 116)
SEEDS, WIDTHS = (1461, 1462), (1024, 2048)
T = 512
read = channel_budget.read


def inputs(out, names, full, compact):
    """Rebuild all F158 original cases, then select by length only."""
    assert not (out/'inputs.json').exists()
    original = read(names/'setup.json')
    assert digest(names/'setup.json') == read(names/'verified.json')['setup']
    assert digest(names/'setup.json') == '2e0c31157c53724ebc0ec7ac5900049b891f030af17d8448c488f89cd866ee42'
    shards = read(full/'setup.json')['stream']['corpus']['shards']
    raw = audit.rebuild(original, shards)
    all_rows = original['rows'] + original['pilot']
    valid = [i for i, r in enumerate(all_rows) if r['target']+len(r['pair'][0]) <= T]
    rows = [all_rows[i] for i in valid]
    assert tuple(sum(r['group'] == g for r in rows[:-32]) for g in range(3)) == COUNTS
    assert rows[-32:] == original['pilot'] and len(rows) == len({r['doc'] for r in rows}) == 402
    data = json.loads((audit.DATA/'data01.json').read_bytes())
    ids = story_name.expand(rows, data)[:, :, :, :T].contiguous().numpy()
    assert np.array_equal(ids, raw[valid, :, :, :T])
    np.save(out/'inputs.npy', ids, allow_pickle=False)
    write(out/'inputs.json', dict(rows=rows, ids=digest(out/'inputs.npy'), names=digest(names/'setup.json'),
                                  shards=shards, selector=digest(Path(audit.__file__)),
                                  original=original['inputs'], sha=sha256(ids).hexdigest()))
    print('Retained', COUNTS, 'and', len(original['pilot']), 'pilots')


def load_inputs(out, names, full, independent=False):
    case = read(out/'inputs.json')
    assert case['names'] == digest(names/'setup.json') and case['selector'] == digest(Path(audit.__file__))
    assert case['shards'] == read(full/'setup.json')['stream']['corpus']['shards']
    assert digest(out/'inputs.npy') == case['ids']
    base = read(names/'setup.json')
    rows = [r for r in base['rows']+base['pilot'] if r['target']+len(r['pair'][0]) <= T]
    assert rows == case['rows'] and len(rows) == sum(COUNTS)+32
    if independent:
        data = json.loads((audit.DATA/'data01.json').read_bytes())
        ids = audit.contexts(rows, data)[:, :, :, :T].copy()
    else:
        ids = np.load(out/'inputs.npy', allow_pickle=False)
    assert sha256(ids).hexdigest() == case['sha'] and ids.shape == (402, 2, 2, T)
    return rows, ids


def sources(out, names, full, compact):
    assert read(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    assert read(compact/'verified.json')['prior'] == digest(full/'verified.json')
    ref = read(full/'verified.json')
    assert ref['setup'] == digest(full/'setup.json')
    assert read(compact/'verified.json')['setup'] == digest(compact/'setup.json')
    for k in ('channel_model', 'crossed', 'story_normalized'):
        assert digest(HERE/(k+'.py')) == read(full/'setup.json')['source'][k]
    assert digest(Path(channel_budget.__file__)) == read(compact/'verified.json')['source']
    return dict(spec_sha256=digest(SPEC), inputs=digest(out/'inputs.json'), full=digest(full/'verified.json'),
                compact=digest(compact/'verified.json'), names=digest(names/'setup.json'),
                driver=digest(Path(__file__)), torch=torch.__version__,
                code={n: digest(HERE/(n+'.py')) for n in ('story_name', 'check_story_name')})


def records(full, compact, wide):
    key = str(wide)
    a, b = read(full/'verified.json'), read(compact/'verified.json')
    group = b['widths'][key]
    assert a['widths'][key]['complete'] and group['complete']
    assert a['widths'][key]['fits'] == group['wide_fits']
    gpu = a['widths'][key]['device']
    for parent, doc, fits in [(full, a, group['wide_fits']), (compact, b, group['fits'])]:
        root = parent/key
        assert doc['verifications'][key] == digest(root/'verified.json')
        verification = read(root/'verified.json')
        assert verification['setup'] == doc['setup'] and verification['device'] == gpu
        assert set(verification['fits']) == set(fits)
        for name, fit in fits.items():
            assert fit['status'] == 'complete' and fit['step'] == 20000 and fit['finite']
            if parent == full:
                subdir, width = root, wide
            else:
                width = int(name.split('-')[0].removeprefix('Dense'))
                subdir = root/str(width)
            arm, seed = fit['arm'], fit['seed']
            record = subdir/f'{arm}-{seed}.json'
            signed = verification['fits'][name]
            meta = read(record)
            assert digest(record) == fit['record'] == signed['record']
            assert meta['checkpoint'] == fit['checkpoint'] == signed['checkpoint']
            assert (meta['arm'], meta['width'], meta['seed']) == (arm, width, seed)
            assert meta['device'] == gpu and meta['setup'] == doc['setup']
            assert meta['status'] == 'complete' and meta['step'] == 20000
            assert name == (f'{arm}-{seed}' if parent == full else f'Dense{width}-{seed}')
            yield f'{arm}{width}-{seed}', (arm, width, record.with_suffix('.pt'), fit['checkpoint'])


def readers(full, compact, wide):
    for label, (arm, width, path, expected) in records(full, compact, wide):
        assert digest(path) == expected
        model = (channel_model.Reader(arm, width) if width == wide else channel_budget.Dense(width))
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        yield label, model.eval().cuda(), expected
        del model


def wrapper(model):
    def call(x, erase=False):
        assert not erase
        return model(x).float()  # Widen BF16 exactly before NumPy conversion.
    return call


@torch.inference_mode()
def scores(model, rows, ids, independent=False):
    assert len(rows) % 2 == 0
    # Retain F158's exact two-story batch shape, supplying only 512 bytes.
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        if independent:
            with patch.object(audit, 'WIDTH', T):
                result = audit.log_scores(wrapper(model), rows, ids, False, 'cuda')
        else:
            with patch.object(story_name, 'T', T):
                result = story_name.score(wrapper(model), rows, torch.from_numpy(ids))
    assert np.isfinite(result).all() and result.shape == (len(rows), 2, 2)
    return result


@torch.inference_mode()
def suffix(model, rows, ids, backend='cuda'):
    # Check every candidate byte separately. The first prediction alone
    # cannot detect leakage restricted to a later position in the name.
    assert len(rows) == len(ids) and len(rows) > 0 and len(rows) % 2 == 0
    if len(rows) > 2:
        return max(suffix(model, rows[i:i+2], ids[i:i+2], backend)
                   for i in range(0, len(rows), 2))
    tokens = torch.as_tensor(ids[:2].reshape(-1, T), device=backend, dtype=torch.long)
    pos = torch.tensor([r['target'] for r in rows[:2]], device=backend).repeat_interleave(4)
    length = torch.tensor([len(r['pair'][0]) for r in rows[:2]], device=backend).repeat_interleave(4)
    largest = 0.
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast(backend, dtype=torch.bfloat16):
        baseline = model(tokens)
        assert torch.isfinite(baseline).all()
        for offset in range(4):
            if not (length > offset).any():
                continue
            mask = torch.arange(T, device=backend) < (pos+offset)[:, None]
            moved = model(torch.where(mask, tokens, 255-tokens))
            assert torch.isfinite(moved).all() and not torch.equal(baseline[~mask], moved[~mask])
            largest = max(largest, float((baseline[mask]-moved[mask]).abs().amax()))
    return largest


def setup(out, names, full, compact, wide):
    path = out/f'pilot-{wide}.json'
    assert not path.exists()
    gpu = read(full/'verified.json')['widths'][str(wide)]['device']
    assert device(gpu['name']) == gpu
    rows, ids = load_inputs(out, names, full)
    rows, ids = rows[-32:], ids[-32:]
    fits = {}
    for label, model, sha in readers(full, compact, wide):
        raw = scores(model, rows, ids)
        second = scores(model, rows, ids, True)
        stats, _, _ = story_name.measures(raw, rows)
        gap = float(np.abs(raw-second).max())
        fits[label] = dict(checkpoint=sha, stats=stats, raw=raw.tolist(), gap=gap, suffix=suffix(model, rows, ids))
        print(wide, label, 'near', stats['accuracy'], 'gap', gap)
    write(path, dict(**sources(out, names, full, compact), fits=fits, device=gpu))


def observations(paths, info):
    out, names, full, compact = paths
    rows, ids = load_inputs(out, names, full)
    stats = story_name.controls(rows)
    assert stats == info['controls']
    checks = []
    for wide in WIDTHS:
        study = info['checks'][str(wide)]
        assert all(study[k] == v for k, v in sources(*paths).items())
        expected = dict(records(full, compact, wide))
        assert set(expected) == set(study['fits'])
        assert study['device'] == read(full/'verified.json')['widths'][str(wide)]['device']
        for name, fit in study['fits'].items():
            assert expected[name][-1] == fit['checkpoint']
            raw = np.asarray(fit['raw'])
            assert np.isfinite(raw).all() and raw.shape == (32, 2, 2)
            audit.compare_stats(fit['stats'], audit.summary(audit.outcomes(raw, rows[-32:])))
            assert all(math.isfinite(fit[k]) and fit[k] >= 0 for k in ('gap', 'suffix'))
            checks.append((name.startswith(f'Dense{wide}-'), fit))
    assert len(checks) == 26
    near = [r['stats']['accuracy'] for is_dense, r in checks if is_dense]
    assert len(near) == 4
    result = []
    def add(metric, group, value, count):
        result.append(dict(metric=metric, group=group, value=value, count=count))
    add('errors', 'inputs', int(len(ids) != 402), len(ids))
    add('verified', 'checkpoints', 1, len(checks))
    add('errors', 'known decisions', sum((r['accuracy'], r['both']) != e for r, e in
        zip(stats, ((1., len(rows)), (0., 0), (.5, 0)), strict=True)), len(stats))
    add('accuracy', 'near dense', min(near), len(near)*32)
    add('suffix', 'before names', max(r['suffix'] for _, r in checks), len(checks))
    add('replay', 'pilot log scores', max(r['gap'] for _, r in checks), len(checks)*32)
    return result


def admitted(paths, info):
    assert all(info[k] == v for k, v in sources(*paths).items())
    assert observations(paths, info) == info['observations']
    spec = read(SPEC)
    for obs, rule in zip(info['observations'], spec['input']+spec['control']+spec['measurement'], strict=True):
        assert all(obs[k] == rule[k] for k in ('metric', 'group'))
        assert obs['count'] >= rule['min_count']
        v, limit = obs['value'], rule['limit']
        assert {'==': v == limit, '<=': v <= limit, '>=': v >= limit}[rule['op']], obs


def combine(*paths):
    out, names, full, _ = paths
    assert not (out/'setup.json').exists()
    rows, _ = load_inputs(out, names, full)
    info = dict(**sources(*paths), controls=story_name.controls(rows),
                checks={str(w): read(out/f'pilot-{w}.json') for w in WIDTHS})
    info['observations'] = observations(paths, info)
    write(out/'setup.json', info)
    print(info['observations'])
    admitted(paths, info)


def run(out, names, full, compact, wide, verify=False):
    begin = time.monotonic()
    paths = (out, names, full, compact)
    info = read(out/'setup.json')
    admitted(paths, info)
    gpu = info['checks'][str(wide)]['device']
    assert gpu == device(gpu['name'])
    rows, ids = load_inputs(out, names, full, independent=verify)
    rows, ids = rows[:-32], ids[:-32]
    rawfile = out/f'scores-{wide}.json'
    if verify:
        original = read(rawfile)
        assert original['setup'] == digest(out/'setup.json') and original['device'] == gpu
    else:
        assert not rawfile.exists()
    fits = {}
    for name, model, sha in readers(full, compact, wide):
        raw = scores(model, rows, ids, verify)
        stats, offset = [], 0
        for n in COUNTS:
            block = slice(offset, offset+n)
            if verify:
                rebuilt = audit.summary(audit.outcomes(raw[block], rows[block]))
                audit.compare_stats(original['fits'][name]['stats'][len(stats)], rebuilt)
                stats.append(rebuilt)
            else:
                stats.append(story_name.measures(raw[block], rows[block])[0])
            offset += n
        if verify:
            previous = original['fits'][name]
            assert previous['sha'] == sha
            gap = float(np.abs(raw-np.asarray(previous['raw'])).max())
            assert gap < 1e-7
            fits[name] = dict(stats=stats, sha=sha, error=gap)
        else:
            fits[name] = dict(stats=stats, sha=sha, raw=raw.tolist())
        print(wide, name, [s['both'] for s in stats])
        assert time.monotonic()-begin < 600
    result = dict(fits=fits, device=gpu, seconds=time.monotonic()-begin, setup=digest(out/'setup.json'))
    if verify:
        assert fits.keys() == original['fits'].keys()
        assert result['seconds']+original['seconds'] < 600
        result.update(raw=digest(rawfile))
        write(out/f'verified-{wide}.json', result)
    else:
        write(rawfile, result)


def decisions(pairs):
    assert len(pairs) == len(SEEDS)
    if any(p['dense'] < COUNTS[-1]/2 for p in pairs):
        return 'weak-control'
    if all(p['cycle'] >= COUNTS[-1]/2 and p['ci'][0] >= -.1 for p in pairs):
        return 'retained'
    if all(p['ci'][1] < -.1 for p in pairs):
        return 'deficit'
    return 'uncertain'


def contrasts(fits, rows, wide, draws):
    long_rows = rows[-COUNTS[-1]:]
    pairs = []
    for seed in SEEDS:
        def successes(arm):
            z = fits[f'{arm}{wide}-{seed}']['raw'][-len(long_rows):]
            return audit.outcomes(z, long_rows)['both']
        dense, cycle = successes('Dense'), successes('Cycle')
        gaps = cycle.astype(float)-dense
        ci = np.quantile(gaps[draws].mean(1), [.025, .975]).tolist()
        pairs.append(dict(seed=seed, dense=int(dense.sum()), cycle=int(cycle.sum()),
                          gap=float(gaps.mean()), ci=ci))
    return dict(pairs=pairs, decision=decisions(pairs))


def report(*paths):
    out, names, full, _ = paths
    info = read(out/'setup.json')
    admitted(paths, info)
    rows, _ = load_inputs(out, names, full)
    rows = rows[:-32]
    rng = np.random.default_rng(168)
    draws = [rng.integers(n, size=(5000, n)) for n in COUNTS]
    groups = {}
    for wide in WIDTHS:
        key = str(wide)
        rawfile, signed = out/f'scores-{wide}.json', out/f'verified-{wide}.json'
        v, raw = read(signed), read(rawfile)
        assert v['raw'] == digest(rawfile) and v['setup'] == raw['setup'] == digest(out/'setup.json')
        pilots = info['checks'][key]['fits']
        assert set(pilots) == set(v['fits']) == set(raw['fits'])
        for label, rec in raw['fits'].items():
            check = v['fits'][label]
            assert rec['sha'] == check['sha'] == pilots[label]['checkpoint'] and check['error'] < 1e-7
            pos = 0
            for i, n in enumerate(COUNTS):
                values = audit.outcomes(rec['raw'][pos:pos+n], rows[pos:pos+n])
                stats = audit.summary(values)
                audit.compare_stats(rec['stats'][i], stats)
                audit.compare_stats(rec['stats'][i], check['stats'][i])
                stats['ci'] = np.quantile(values['both'][draws[i]].mean(1), [.025, .975]).tolist()
                rec['stats'][i] = stats
                pos += n
        groups[key] = dict(verification=digest(signed), fits=raw['fits'], device=v['device'],
                           comparison=contrasts(raw['fits'], rows, wide, draws[-1]))
        print(wide, groups[key]['comparison'])
    write(out/'verified.json', dict(widths=groups, setup=digest(out/'setup.json'), rows=rows,
                                     verdict=groups['2048']['comparison']['decision']))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F168 requires assertions')
    paths = [Path(s) for s in sys.argv[2:6]]
    paths[0].mkdir(parents=True, exist_ok=True)
    action = sys.argv[1]
    if action in ('run', 'verify'):
        run(*paths, int(sys.argv[6]), verify=action == 'verify')
    elif action == 'setup':
        setup(*paths, int(sys.argv[6]))
    else:
        {'inputs': inputs, 'combine': combine, 'report': report}[action](*paths)
