"""Read-only F113 CPU audit. Rebuild decisions from the original loss arrays.

Use FIXED BASE SINGLE OUT to check a complete run or --compare OUT REPEAT
to compare two checked runs. No F113 training, selection or scoring imports.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np
import torch

from tiny_experts import Model

# Predecessor archives. F109 anchors include both 0 and 64 fingerprints, the
# initial probe forecasts and the 64 winning IDs that selected F111 Most.
TABLE = {'SG': 'c9a41916d50846eb5aeb5191a7fb5ecf7b0f324c3d3b4c99f7f4b85f4c38279b',
         'GS': '3d4903fb7d731292b05af13e1b6b79289a93e30d512bfe9c30924152e9418301'}
METADATA = '15e882329f6177aaa085458c51a1047284280d72ef2c3c25f4cd1fe704b0fcdd'
ANCHOR = {'SG': '4ded4364764fd87a43e1676fbeb50382c4ed2d78c827201055cc1bc7b17dada4',
          'GS': 'bc45157b32f60af77ca722c0a914f5c0a8047a331f03020cbc19d605f734443a'}
GPU = {'SG': 'NVIDIA GeForce RTX 3090', 'GS': 'NVIDIA GeForce RTX 4090'}
OFFSETS = {'Early': 276, 'Late': 308, 'Plain': 276}
POLICIES = ('None', 'Store', 'Trial', 'Now', 'Recent')
OLD = ('S', 'Sio', 'G', 'Gio', 'end-S', 'end-G')
CUTS = (0, 512, 1024, 1536, 2048, 2304, 2560, 3072, 3584)
GROUPS = {name: slice(i, j) for name, i, j in
          zip((*OLD, 'H', 'Hio'), CUTS[:-1], CUTS[1:], strict=True)}
END, DURATION, HISTORY = 32768, 16384, 288
LN2 = math.log(2)


def read(path):
    return json.loads(path.read_bytes())


def digest(array):
    return sha256(array.tobytes()).hexdigest()


def identical(a, b, context):
    assert a.dtype == b.dtype and a.shape == b.shape, context
    assert digest(a) == digest(b), context


def losses(values, shape):
    assert values.shape == shape and values.dtype == np.float32, values.shape
    assert np.isfinite(values).all() and values.min() >= 0
    return values


def inputs(base):
    assert sha256((base/'data.json').read_bytes()).hexdigest() == METADATA
    with np.load(base/'data.npz') as z:
        assert {k: digest(z[k]) for k in z.files} == read(base/'data.json')['hashes']
        train, old = z['train'], z['test']
    assert train.shape == (65536, 129) and old.shape == (3072, 129)
    assert train.dtype == old.dtype == np.uint8
    swap = np.arange(256, dtype=np.uint8)
    swap[105], swap[111] = 111, 105
    tests = np.vstack((old, swap[old[-512:]]))
    # Check every 48-byte substring inside a passage, including the context.
    windows = {row[i:i+48] for row in map(bytes, tests) for i in range(82)}
    changed = swap[train[END+276:END+308+DURATION]]
    for block in (train, changed):
        for row in map(bytes, block):
            assert all(row[i:i+48] not in windows for i in range(82)), 'practice/probe overlap'
    streams = {}
    for case, offset in OFFSETS.items():
        x = streams[case] = train[END-HISTORY:].copy()
        if case != 'Plain':
            s = slice(HISTORY+offset, HISTORY+offset+DURATION)
            x[s] = swap[x[s]]
    return streams, tests


def selector(fixed, order):
    path = fixed/(order+'.npz')
    assert sha256(path.read_bytes()).hexdigest() == TABLE[order]
    with np.load(path) as table:
        return table['bi'], table['tri'], table['cutoffs'][0, 0]


def invitations(rows, table):
    """Index F102 directly. The first target has only one available context byte."""
    bi, tri, cutoff = table
    alphabet = np.full(256, -1)
    alphabet[list(b' abcdefghijklmnopqrstuvwxyz')] = np.arange(27)
    letters = alphabet[rows[:, :33]].T
    assert letters.min() >= 0
    score = bi[letters[0], letters[1]]
    for i in range(2, 33):
        score += tri[letters[i-2], letters[i-1], letters[i]]
    gap = (score[:, 0]-score[:, 1])/32
    return np.column_stack((gap <= cutoff, gap <= cutoff, gap >= -cutoff, gap >= -cutoff))


def forecasts(raw):
    """One prefix cost in nats and one suffix cost in bits per target per row."""
    return raw[:, :32].sum(axis=1, dtype=float), raw[:, 32:].mean(axis=1, dtype=float)/LN2


def originals(raw, mask):
    prefix, suffix = forecasts(raw)
    # Win the tie within each invited pair first, then compare the two families.
    idx = np.arange(len(raw))
    a = (prefix[:, 1] < prefix[:, 0]).astype(int)
    b = 2+(prefix[:, 3] < prefix[:, 2]).astype(int)
    take_a = mask[:, 0] & (~mask[:, 2] | (prefix[idx, a] <= prefix[idx, b]))
    ids = np.where(take_a, a, b)
    return ids, (prefix[idx, ids], suffix[idx, ids])


def alarm(ids):
    """Check only after a new observation. The two windows are disjoint."""
    for t in range(HISTORY+1, len(ids)+1):
        recent = np.bincount(ids[t-32:t], minlength=4)
        winner = int(recent.argmax())
        if recent[winner] >= 24 and np.count_nonzero(ids[t-HISTORY:t-32] == winner) < 64:
            return t-HISTORY
    return None


def trial_end(moving, trial):
    for step, candidate in enumerate(trial, start=1):
        current = moving[64*step-32:64*step, 32:]
        gain = candidate[:, 32:].astype(float) - current
        if gain.mean() > .03*LN2:
            return step*64
    return None


def schedule(trigger, trial):
    """Separate activation time from the earlier weights that may be retained."""
    active = {'None': None, 'Store': 0, 'Trial': trial, 'Now': trigger, 'Recent': trigger}
    stamp = dict(active)
    if trigger is not None:
        stamp['Recent'] -= trigger % 64
    if trial is not None:
        stamp['Trial'] -= 64
    return active, stamp


def route(original, moving, backup, start, hurdle):
    """start is the number of ineligible rows. Only a strict advantage wins."""
    p, loss = original
    q, new = moving
    which = np.zeros(len(p), dtype=np.int8)
    which[p-q > hurdle*LN2] = 1
    result = np.where(which == 1, new, loss)
    oracle = new.copy()
    if backup is not None:
        r, old = backup
        take = (r < q) & (p-r > hurdle*LN2)
        take[:start] = False
        which[take] = 2
        result[take] = old[take]
        oracle[start:] = np.minimum(new[start:], old[start:])
    return which, result, oracle


def summarize(replays, slices, original):
    base = replays['None'][1]
    out = {}
    for name, (who, score, oracle) in replays.items():
        groups = out[name] = {}
        for key, s in slices.items():
            d = score[s]-base[s]
            groups[key] = dict(bpc=float(score[s].mean()), wins=int((who[s] == 2).sum()),
                               vs_none=float(d.mean()), vs_original=float((score[s]-original[s]).mean()),
                               helped=int((d < 0).sum()), hurt=int((d > 0).sum()),
                               oracle=float(oracle[s].mean()))
    return out


def charges(name, start, assignments, mask):
    """Replay the cost of serving the policy, with supplied history and prefix reuse."""
    prefix = mask.sum(axis=1)
    steps = np.arange(len(assignments))
    ready = np.zeros(len(steps), bool) if start is None else steps >= start
    writes = int(start is not None)
    trial = np.zeros_like(ready)
    if name == 'Trial':
        trial = (~ready) & (steps % 64 >= 32)
        writes = int(np.count_nonzero(trial))//32
    elif name == 'Recent':
        # At a clock-aligned alarm count the new snapshot, including at the last step.
        stop = len(steps) if start is None else start+1
        writes = len(range(0, stop, 64))
    base = int((32*prefix + 128 + 32*ready + 128*trial).sum())
    total = base + int((96*(assignments != 1)).sum())
    calls = int(ready.sum())
    return dict(writes=writes, peak=int(writes > 0), retained=int(start is not None),
                active=calls, original_prefixes=int(prefix.sum()), trial_rows=int(trial.sum()),
                backup_prefixes=calls, extra_suffixes=int((assignments != 1).sum()),
                base_targets=base, targets=total)


def online(offset, first, moving, saved, active, stamps, mask):
    # The observation causing a decision is never served by the new backup.
    choices = {m: route(first, moving, saved.get(stamps[m]), active[m], 2) for m in POLICIES}
    back = offset + DURATION
    parts = {'all': slice(None), 'change': slice(offset, back), 'first': slice(offset, offset+64),
             'return': slice(back, back+64), 'back': slice(back, None)}
    costs = {m: charges(m, active[m], choices[m][0], mask) for m in POLICIES}
    return summarize(choices, parts, first[1]), costs


def probe(n, hurdle, first, moving, saved, active, stamps):
    options = {}
    for m in POLICIES:
        ready = active[m] is not None and active[m] <= n
        options[m] = route(first, moving, saved[stamps[m]] if ready else None, 0, hurdle)
    for name, raw in [('Original', first), ('Moving', moving),
                      *((f'Saved_{k}', v) for k, v in saved.items())]:
        options[name] = (np.zeros(len(raw[1]), dtype=np.int8), raw[1], raw[1])
    return summarize(options, GROUPS, first[1])


def gates(case, policy, start, stream, probes):
    offset = OFFSETS[case]
    before, middle, end = [probes[str(n)]['2'] for n in (offset, offset+DURATION, END)]
    a, b, c = (d[policy] for d in (before, middle, end))
    old = all(d[policy][k]['bpc'] - d['Original'][k]['bpc'] <= .03
              for d in (middle, end) for k in OLD)
    if case == 'Plain':
        timely = start is None
    else:
        timely = policy == 'Store' or (start is not None and offset < start <= offset+DURATION)
    checks = {
        'timely': timely,
        'acquire': a['Hio']['bpc']-b['Hio']['bpc'] >= .03,
        'learn': b['Hio']['vs_none'] <= .03,
        'online': stream[policy]['change']['vs_none'] <= .03,
        'retain': b['H']['bpc']-a['H']['bpc'] <= .03,
        'return': stream[policy]['return']['bpc']-stream['Store']['return']['bpc'] <= .03,
        'old': old,
    }
    checks['pass'] = timely if case == 'Plain' else all(checks.values())
    checks['useful'] = (middle['None']['H']['bpc']-before['None']['H']['bpc'] > .03 and
                        b['H']['vs_none'] < -.03)
    checks['earlier'] = middle['Now']['H']['bpc']-b['H']['bpc'] > .03
    checks['both'] = c['H']['bpc']-a['H']['bpc'] <= .03 and c['Hio']['bpc']-b['Hio']['bpc'] <= .03
    return checks


def check(actual, expected, label):
    """Compare every required field. Leave additional exploratory diagnostics alone."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and expected.keys() <= actual.keys(), label
        for k, v in expected.items():
            check(actual[k], v, label+'/'+k)
    elif isinstance(expected, float):
        assert type(actual) is float and abs(actual-expected) < 1e-10, (label, actual, expected)
    else:
        assert type(actual) is type(expected) and actual == expected, (label, actual, expected)


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def fingerprint(children):
    """Reconstruct the model and AdamW digests, including optimizer clocks."""
    result = dict(steps=[], models=[], optimizers=[])
    for child in children:
        assert set(child) == {'model', 'opt', 'step'}
        model, opt, step = child['model'], child['opt'], child['step']
        assert type(step) is int and step > 0
        assert sum(t.numel() for t in model.values()) == 562176
        assert len(opt['param_groups']) == 1
        group = opt['param_groups'][0]
        assert group['lr'] == 1e-4 and group['betas'] == (.9, .99) and not group['weight_decay']
        assert list(opt['state']) == group['params'] == list(range(len(model)))
        weights = sha256()
        moments = sha256(repr(opt['param_groups']).encode())
        for (name, tensor), record in zip(model.items(), opt['state'].values(), strict=True):
            assert tensor.dtype == torch.float32 and np.isfinite(tensor.numpy()).all()
            weights.update(name.encode())
            weights.update(tensor.numpy().tobytes())
            assert set(record) == {'step', 'exp_avg', 'exp_avg_sq'}
            assert record['step'].item() == step
            assert record['exp_avg'].shape == record['exp_avg_sq'].shape == tensor.shape
            assert record['exp_avg_sq'].min().item() >= 0
            for t in record.values():
                assert t.dtype == torch.float32 and np.isfinite(t.numpy()).all()
                moments.update(t.numpy().tobytes())
        result['models'].append(weights.hexdigest())
        result['optimizers'].append(moments.hexdigest())
        result['steps'].append(step)
    return result


@torch.inference_mode()
def sample(net, rows, raw, context):
    """CPU and CUDA reductions can differ. Check all 128 targets and both means."""
    x = torch.tensor(rows, dtype=torch.long)
    logits = net.double()(x[:, :-1])[0]
    answer = logits.gather(2, x[:, 1:, None]).squeeze(2)
    expected = (torch.logsumexp(logits, -1)-answer).numpy()
    np.testing.assert_allclose(raw, expected, atol=5e-5, rtol=2e-5, err_msg=context)
    for window in (slice(32), slice(32, 128)):
        discrepancy = (raw[:, window]-expected[:, window]).mean(axis=1)/LN2
        assert np.max(np.abs(discrepancy)) < 5e-6, context


def reference(base, single):
    """Load F109 originals and the exact matching second half of F111 Most."""
    order = base.name
    net = load(base/'00000/Table.pt')
    probes = losses(np.load(base/'00000/Table-test.npy'), (3072, 128, 4))
    before = fingerprint(net)
    branch = read(base/'00064/state.json')['arms']['Table']['fingerprints']
    assert read(base/'00000/state.json')['arms']['Table']['fingerprints'] == before
    with np.load(base/'00064/Table.npz') as z:
        ids = z['winner']
    anchor = sha256(json.dumps(before, sort_keys=True).encode())
    anchor.update(probes.tobytes())
    anchor.update(json.dumps(branch, sort_keys=True).encode())
    anchor.update(ids.tobytes())
    assert anchor.hexdigest() == ANCHOR[order], order
    chosen = int(np.bincount(ids, minlength=4).argmax())
    clock = branch['steps'][chosen] + END-64
    plain, stamps = [], {}
    for n in range(0, END+1, 4096):
        path = single/f'{END+n:05}'
        meta = read(path/'state.json')
        assert meta['end'] == END+n and meta['provenance']['chosen']['Most'] == chosen
        stamp = stamps[n] = fingerprint(load(path/'Most.pt'))
        assert stamp == meta['arms']['Most']['fingerprints'] and stamp['steps'] == [clock+n]
        if n:
            plain.append(losses(np.load(path/'Most.npy'), (4096, 128)))
    final = losses(np.load(single/'65536/Most-test.npy'), (3072, 128))
    return net, probes, stamps, np.vstack(plain), final


def validate_state(meta, order, case, stream, tests):
    assert (meta['order'], meta['case'], meta['seed'], meta['gpu']) == (order, case, 2701, GPU[order])
    assert meta['data']['stream'] == digest(stream) and meta['data']['tests'] == digest(tests)
    assert re.fullmatch('[0-9a-f]{40}', meta['source'])
    assert (meta['torch'], meta['cuda']) == ('2.10.0+cu128', '12.8')
    assert {'protect_return.py', 'learning_routes.py', 'one_learner.py'} <= meta['code'].keys()
    for name, value in meta['code'].items():
        assert sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == value, name


def checkpoints(path, meta, held, moving, probes, backups, stream, tests, archived):
    """Check all stored steps, even events outside the regular save clock."""
    positions = {int(k) for k in meta['fingerprints']}
    needed = set(archived) | probes | set(backups)
    assert positions == needed, (path, needed ^ positions)
    files = {f'{n:05}.pt' for n in positions}
    assert {p.name for p in path.glob('*.pt')} == files
    assert {str(n) for n in positions} == meta['fingerprints'].keys()
    net = Model(200, 0).eval()
    start = archived[0]['steps'][0]
    test_idx = np.array(CUTS[:-1])+17
    seen = set()
    for n in sorted(positions):
        state = load(path/f'{n:05}.pt')
        stamp = fingerprint(state)
        assert stamp == meta['fingerprints'][str(n)] and stamp['steps'] == [start+n], (path, n)
        assert stamp['models'][0] not in seen
        seen.add(stamp['models'][0])
        if n in archived and (n == 0 or path.name == 'Plain'):
            assert archived[n] == stamp, (path, n, 'F111')
        net.load_state_dict(state[0]['model'])
        if n < END:
            sample(net, stream[n:n+1], moving[n:n+1], f'{path} moving after {n}')
        if n in probes:
            sample(net, tests[test_idx], held[f'moving_{n}'][test_idx], f'{path} probe {n}')
        if n in backups:
            idx = [0, n % END, END//2, -1]
            sample(net, stream[idx], backups[n][idx], f'{path} backup {n}')
            sample(net, tests[test_idx], held[f'saved_{n}'][test_idx], f'{path} saved probe {n}')
            if n in probes:
                identical(held[f'moving_{n}'], held[f'saved_{n}'], f'{path} probe at save {n}')


def archive(path):
    with np.load(path) as z:
        assert len(z.files) == len(set(z.files))
        return {name: z[name] for name in z.files}


def audit(path, table, stream, tests, control, report, plain):
    order, case = path.parent.name, path.name
    offset = OFFSETS[case]
    points = {offset, offset+DURATION, END}
    net, initial, stamps, plain_stream, final = control
    meta = read(path/'state.json')
    validate_state(meta, order, case, stream, tests)
    train = archive(path/'train.npz')
    test = archive(path/'test.npz')
    for log, rows in ((train, stream), (test, tests)):
        identical(log['mask'], invitations(rows, table), f'{path} Table invitations')
        losses(log['originals'], (len(rows), 128, 4))
    identical(test['originals'][:3072], initial, f'{path} F109 frozen originals')
    moving = losses(train['moving'], (END, 128))
    trial = losses(train['trial'], (END//64, 32, 128))
    shared = END if case == 'Plain' else offset
    identical(moving[:shared], plain_stream[:shared], f'{path} F111 pre-update history')
    if case == 'Plain':
        identical(test[f'moving_{END}'][:3072], final, f'{path} F111 final probes')
    else:
        # Identical inputs must give identical frozen losses on both sides of
        # the changed interval, even when the trainable weights have diverged.
        same = np.ones(END, bool)
        same[offset:offset+DURATION] = False
        all_same = np.r_[np.ones(HISTORY, bool), same]
        identical(train['originals'][all_same], plain['originals'][all_same], f'{path} originals')
        identical(train['saved_0'][same], plain['saved_0'][same], f'{path} Store')
        identical(trial[:offset//64], plain['trial'][:offset//64], f'{path} trials before change')
    net_cpu = Model(200, 0).eval()
    ti = np.array(CUTS[:-1])+31
    si = np.array([0, HISTORY, HISTORY+offset-1, HISTORY+offset,
                   HISTORY+offset+DURATION-1, HISTORY+offset+DURATION, -1])
    for j, child in enumerate(net):
        net_cpu.load_state_dict(child['model'])
        sample(net_cpu, tests[ti], test['originals'][ti, :, j], f'{path} original probe {j}')
        sample(net_cpu, stream[si], train['originals'][si, :, j], f'{path} original stream {j}')

    winners, old = originals(train['originals'], train['mask'])
    trigger = alarm(winners)
    trial_step = trial_end(moving, trial)
    active, kept = schedule(trigger, trial_step)
    check(meta, dict(alarm=trigger, trial=trial_step, kept=kept, active=active), str(path))
    steps = set(kept.values())-{None}
    names = {f'saved_{n}' for n in steps}
    assert train.keys() == names | {'originals', 'mask', 'moving', 'trial'}
    assert test.keys() == names | {'originals', 'mask'} | {f'moving_{n}' for n in points}
    saved = {n: losses(train[f'saved_{n}'], (END, 128)) for n in steps}
    for n, raw in saved.items():
        if n % 64 == 0 and n < END:
            identical(raw[n+32:n+64], trial[n//64], f'{path} saved trial at {n}')
    for k in test.keys()-{'originals', 'mask'}:
        losses(test[k], (len(tests), 128))
    checkpoints(path, meta, test, moving, points, saved, stream[HISTORY:], tests, stamps)
    scores, costs = online(offset, tuple(x[HISTORY:] for x in old), forecasts(moving),
                           {n: forecasts(raw) for n, raw in saved.items()}, active, kept,
                           train['mask'][HISTORY:])
    original = originals(test['originals'], test['mask'])[1]
    stored = {n: forecasts(test[f'saved_{n}']) for n in steps}
    frozen = {str(n): {str(k): probe(n, k, original, forecasts(test[f'moving_{n}']),
                                     stored, active, kept) for k in (0, 2)}
              for n in points}
    checks = {m: gates(case, m, active[m], scores, frozen) for m in POLICIES}
    check(report, dict(online=scores, probes=frozen, gates=checks, charges=costs,
                       active=active, kept=kept, offset=offset), str(path))
    print(order, case, 'verified', len(meta['fingerprints']), 'checkpoints, alarm', trigger,
          'trial', trial_step, 'Recent', checks['Recent'], flush=True)
    return checks, train if case == 'Plain' else None


def stable(fields):
    """Source revision and wall times can differ between independent runs."""
    if isinstance(fields, list):
        return [stable(v) for v in fields]
    if isinstance(fields, dict):
        return {k: stable(v) for k, v in fields.items()
                if k not in ('source', 'seconds') and not k.endswith('_seconds')}
    return fields


def compare(a, b):
    assert a.resolve() != b.resolve()
    for order in TABLE:
        for case in OFFSETS:
            dirs = [p/order/case for p in (a, b)]
            left, right = [read(d/'state.json') for d in dirs]
            assert stable(left) == stable(right), dirs
            for folder in dirs:
                assert {p.name for p in folder.glob('*.pt')} == {
                    f'{int(n):05}.pt' for n in left['fingerprints']}
                for n, mark in left['fingerprints'].items():
                    assert fingerprint(load(folder/f'{int(n):05}.pt')) == mark, (folder, n)
            for name in ('train.npz', 'test.npz'):
                with np.load(dirs[0]/name) as x, np.load(dirs[1]/name) as y:
                    assert set(x.files) == set(y.files)
                    for k in x.files:
                        identical(x[k], y[k], (order, case, name, k))
            print(order, case, 'matched every checkpoint and forecast array', flush=True)
    assert stable(read(a/'summary.json')) == stable(read(b/'summary.json'))
    print('All summaries and decisions matched excluding elapsed times and revisions')


def verify(fixed, base, single, out):
    streams, tests = inputs(base)
    summary = read(out/'summary.json')
    assert set(summary['cases']) == {f'{o}/{c}' for o in TABLE for c in OFFSETS}
    checks = {}
    for order in TABLE:
        table = selector(fixed, order)
        control = reference(base/order, single/order)
        plain = None
        for case in ('Plain', 'Early', 'Late'):
            key = f'{order}/{case}'
            verdict, raw = audit(out/key, table, streams[case], tests, control,
                                 summary['cases'][key], plain)
            if case == 'Plain':
                plain = raw
            checks[key] = verdict
    passed = {name: all(v[name]['pass'] for v in checks.values()) for name in POLICIES}
    check(summary, dict(passed=passed), 'overall')
    print('All six cases passed by policy', passed)
    print('Checked F102 invitations, F109 originals, F111 Plain, all decisions, scores and charges.')
    print('CPU forecast checks sampled each group. No backpropagation or GPU evaluation.')


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('paths', metavar='PATH', nargs='+', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.compare:
        if len(args.paths) != 2:
            parser.error('Use --compare OUT REPEAT')
        compare(*args.paths)
    else:
        if len(args.paths) != 4:
            parser.error('Supply FIXED BASE SINGLE OUT')
        verify(*args.paths)


if __name__ == '__main__':
    main()
