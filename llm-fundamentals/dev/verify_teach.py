"""Read-only independent F121 audit. CLI BASE SINGLE MAP OUT or --compare OUT REPEAT.

The source and map checks extend the F119 and F120 CPU audits. No F121
training, data-generation, decision or reporting functions are imported.
"""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random
import re
from statistics import mean, stdev

import numpy as np
import torch

import verify_progress as progress
import verify_residual as residual
from verify_protect import (LN2, Model, archive, check, digest, fingerprint, identical,
                            load, losses, read, sample)
from verify_spelling import alphabet

ORDERS = ('SG', 'GS')
ARMS = ('Hard', 'Winner', 'Lag', 'Single')
MID = 8192
END = 12288
PROBES = 506
STEPS = (0, 256, 2048, MID, END)
F120 = '0643440f95302e29d043a2a24414d121fd36a81e093ef75001b4b17c18605b04'
BEFORE = {'SG': 'b7b35f643ff92aab6a2080b34d2b0b19b254f3177b83b95d2305fedd6bdd4a14',
          'GS': '1e46cb958d74bcc6f91749de816a90ef01efb094db3f3daaa08b2af8e65789bb'}
SWAP = bytes.maketrans(b'rs', b'sr')


def pin(path, digest_hex):
    assert sha256(path.read_bytes()).hexdigest() == digest_hex, path


def schedule():
    sampled = set(Random(1212701).sample(range(8192), 2048))
    return np.array([i in sampled for i in range(12288)])


def select_rows(plain, reverse, start, blocked, labels):
    """Check every candidate in source order. Do not insert rejected rows."""
    chosen, skipped, stream = [], [], []
    for j in range(start, len(plain)):
        p, q = bytes(plain[j]), bytes(reverse[j])
        assert len(p) == len(q) == 129
        a, b = p.translate(SWAP), q.translate(SWAP)
        windows = set(progress.words((p, a, q, b)))
        if windows & blocked:
            skipped.append(j)
            continue
        blocked.update(windows)
        stream.append(b if labels[len(chosen)] else a)
        chosen.append(j)
        if len(chosen) == len(labels):
            break
    assert len(chosen) == len(labels)
    expected = np.frombuffer(b''.join(stream), dtype=np.uint8).reshape(-1, 129)
    return chosen, skipped, expected


def inputs(base, prior, material, out):
    """Rebuild whole-story reversals, the retained F118 probes and 48-byte exclusions."""
    forms, probes, hashes = progress.inputs(base)
    with np.load(base/'data.npz') as z:
        raw = z['train']
        old = z['test']
    assert material.shape == (8, 7, 1024, 129) and material.dtype == np.uint8
    assert digest(material) == prior['data']['sha256']
    index = prior['data']['indices']
    assert index == sorted(set(index)) and len(index) == 8192
    identical(material[:, 0].reshape(-1, 129), raw[index], 'F120 plain passage order')

    paired = probes['Plain'][2560+progress.PAIRED]
    vowels = probes['Plain'][3072+progress.PAIRED]
    ordinary = probes['rs'][-PROBES:]
    other = probes['Reverse'][-PROBES:]
    changed = np.frombuffer(other.tobytes().translate(SWAP), dtype=np.uint8).reshape(PROBES, 129)
    expected = np.vstack((ordinary, changed))
    assert ordinary.tobytes() == paired.tobytes().translate(SWAP)
    reserved = (old, raw[:32768], material.reshape(-1, 129), paired, vowels, ordinary, other, changed)
    blocked = set()
    for part in reserved:
        blocked.update(progress.words(part))
    flags = schedule()
    data = archive(out/'data.npz')
    assert set(data) == {'train', 'tests', 'reverse'}
    identical(data['reverse'], flags, 'phase, interleaving or randomization')
    identical(data['tests'], expected, 'paired probes')
    # F119 includes the last 288 context rows before source index
    # 32,768 and all subsequent F109 practice.
    first = 32768-progress.HISTORY
    chosen, skipped, selected = select_rows(forms['Plain'], forms['Reverse'],
                                            index[-1]+1-first, blocked, flags)
    identical(data['train'], selected, 'disjoint observed practice')
    meta = read(out/'data.json')
    assert meta == dict(indices=[v+first for v in chosen], omitted=[v+first for v in skipped],
                        sha256={k: digest(v) for k, v in data.items()})
    print('Verified source order, all exclusions,', len(skipped), 'omissions and paired tests')
    return data, hashes


def inherited(single, previous, prior, material, hashes, order):
    root = single/order/'32768'
    state = read(root/'state.json')
    check(state['provenance'], dict(seed=2701, data=hashes, order=order), order)
    children = load(root/'Most.pt')
    assert len(children) == 1
    stamp = fingerprint(children)
    window, = (v for v in prior['records'] if v['order'] == order and v['window'] == 0)
    assert window['stamp'] == state['arms']['Most']['fingerprints'] == stamp
    model = Model(200, 0).eval().double()
    model.load_state_dict(children[0]['model'])
    path = previous/(order+'-0')
    pin(path/'before.npy', BEFORE[order])
    history = np.load(path/'before.npy')
    assert history.shape == (256,) and history.dtype == np.float64 and np.isfinite(history).all()
    ids = [0, 79, 128, 255]
    residual.samples(model, material[0, 0, ids], history[ids])
    case = window['cases']['Partial']
    with np.load(path/'Plain.npz') as z:
        control = z['future'][0]
    # Recompute the original lock, gain and remaining-loss tests from
    # archived F120 arrays. The later F121 results never enter this step.
    residual.inspect(model, path, material[0], case, 'Partial', history.tolist(), control)
    choices = case['decision']['choices']
    assert choices['Stable'] and choices['Gain'] and not choices['Residual']
    threshold = mean(history.tolist()) + 3*stdev(history.tolist())
    return stamp, threshold, case['lock']['permutation'], alphabet(case['lock'])


def assignments(arm, raw, threshold, hard=None):
    """Use the appropriate targets and keep every exact tie on the first copy."""
    n = len(raw)
    if arm == 'Lag':
        assert hard is not None and hard.shape == (n,)
        return np.concatenate((np.zeros(1, np.uint8), hard[:-1]))
    if arm == 'Hard':
        total = raw[:, 32:, 0].sum(axis=1, dtype=np.float64)
        return (total / 96 / LN2 > threshold).astype(np.uint8)
    assert arm in ('Winner', 'Single')
    return raw.sum(axis=1, dtype=np.float64).argmin(axis=1).astype(np.uint8)


def periods(flags):
    assert flags.shape == (END,) and flags.dtype == bool
    assert not flags[MID:].any() and flags.sum() == 2048
    changed = np.flatnonzero(flags)
    return {'mix': slice(0, MID), 'ordinary': np.flatnonzero(~flags[:MID]), 'reversed': changed,
            'first': slice(MID, MID+256), 'last': slice(END-256, END),
            'early_reversed': changed[:256], 'late_reversed': changed[-256:],
            'return': slice(MID, END)}


def forecasts(raw):
    """Reset uniform weights for each row, then update after each suffix character."""
    n, width, copies = raw.shape
    assert width == 128 and copies in (1, 2)
    log_weights = np.full((n, copies), -np.log(copies))
    total = np.zeros(n)
    for cost in raw[:, 32:].transpose(1, 0, 2):
        log_weights -= cost
        observed = np.logaddexp.reduce(log_weights, axis=1)
        total -= observed
        log_weights -= observed[:, None]
    components = raw[:, 32:].sum(axis=1, dtype=float)
    # Check the telescoping identity independently, including large losses.
    best = components.min(axis=1)
    penalty = -np.log(np.exp(best[:, None]-components).mean(axis=1))
    np.testing.assert_allclose(total, best+penalty, atol=1e-10, rtol=1e-12)
    return total/(96*LN2), components/(96*LN2)


def measurements(raw, regions, writes=None):
    aggregate, component = forecasts(raw)
    results = {}
    for name, rows in regions.items():
        positions = component[rows]
        results[name] = dict(n=len(positions), second=None if writes is None else int(writes[rows].sum()),
                             pair=float(aggregate[rows].mean()), core=float(positions[:, 0].mean()),
                             extra=float(positions[:, 1].mean()) if component.shape[1] == 2 else None)
    return results


def measure(raw, tests, changes, flags):
    online = measurements(raw, periods(flags), changes)
    regions = {'ordinary': slice(0, PROBES), 'reversed': slice(PROBES, 2*PROBES)}
    probes = {str(n): measurements(probe, regions) for n, probe in tests.items()}
    copies = raw.shape[2]
    cost = dict(targets=END*128*copies, bytes=562176*12*copies,
                first=int((changes == 0).sum()), second=int((changes == 1).sum()))
    return dict(online=online, probes=probes, cost=cost)


def gates(arms):
    """Recompute each precommitted comparison including the two secondary claims."""
    hard = arms['Hard']

    def held(arm, n, group):
        return arms[arm]['probes'][str(n)][group]['pair']

    initial = held('Hard', 0, 'ordinary')
    learned = held('Hard', MID, 'reversed')
    last = held('Hard', END, 'reversed')
    ok = dict(acquire=learned <= held('Hard', 0, 'reversed')-.03,
              ordinary=all(held('Hard', n, 'ordinary') <= initial+.03 for n in (MID, END)),
              retain=last <= learned+.03,
              final=all(held('Hard', END, k) <= held('Winner', END, k)+.03
                        for k in ('ordinary', 'reversed')),
              online=all(hard['online'][k]['pair'] <= arms['Winner']['online'][k]['pair']+.03
                         for k in ('ordinary', 'reversed', 'return', 'mix')))
    targeting = (last <= held('Lag', END, 'reversed')-.03 and
                 held('Hard', END, 'ordinary') <= held('Lag', END, 'ordinary')+.03)
    prefer = (last <= held('Winner', END, 'reversed')-.03 or
              hard['online']['reversed']['pair'] <= arms['Winner']['online']['reversed']['pair']-.03)
    return dict(**ok, passed=all(ok.values()), targeting=targeting, prefer=all(ok.values()) and prefer)


def separate(snapshots):
    """Require independent mutable storage, including the inherited Adam moments."""
    previous = set()
    for child in snapshots:
        records = child['opt']['state'].values()
        tensors = list(child['model'].values()) + [x for state in records for x in state.values()]
        current = {x.untyped_storage().data_ptr() for x in tensors}
        assert current.isdisjoint(previous), 'shared storage across learners'
        previous.update(current)


def marks(folder, order, arm):
    """Check identities and derive digests from every model and optimizer tensor."""
    count = 1 if arm == 'Single' else 2
    state = read(folder/'state.json')
    assert state['order'] == order and state['arm'] == arm
    assert re.fullmatch(r'[a-f0-9]{40}', state['source'])
    assert isinstance(state['torch'], str) and state['torch']
    assert set(state['fingerprints']) == {str(n) for n in STEPS}
    assert {p.name for p in folder.glob('*.pt')} == {f'{n:05}.pt' for n in STEPS}
    assert {p.name for p in folder.glob('*.npy')} == {
        'choices.npy', 'online.npy', *(f'test_{n:05}.npy' for n in STEPS)}
    for n in STEPS:
        snapshots = load(folder/f'{n:05}.pt')
        assert isinstance(snapshots, list) and len(snapshots) == count
        separate(snapshots)
        stamp = fingerprint(snapshots)
        assert stamp == state['fingerprints'][str(n)], (folder, n)
    return state


def one(stamp, index):
    return tuple(stamp[k][index] for k in ('steps', 'models', 'optimizers'))


def clocks(initial, decisions, stamps, copies, probes):
    """An untouched child must have identical weights, moments and forecasts."""
    assert len(initial['steps']) == 1
    for j in range(copies):
        previous = None
        for n in STEPS:
            now = one(stamps[str(n)], j)
            if previous is None:
                assert now == one(initial, 0)
            else:
                before = one(stamps[str(previous)], j)
                writes = int(np.count_nonzero(decisions[previous:n] == j))
                assert now[0] == before[0]+writes, (previous, n, j, writes)
                if not writes:
                    assert now == before
                    identical(probes[previous][:, :, j], probes[n][:, :, j], (previous, n, j))
            previous = n


def common_history(traces):
    """Two children agree through the forecast preceding their first different write."""
    for a, b in combinations(traces, 2):
        x, y = traces[a], traces[b]
        changed = np.flatnonzero(x['updates'] != y['updates'])
        divergence = int(changed[0]) if len(changed) else len(x['updates'])
        identical(x['raw'][:divergence+1], y['raw'][:divergence+1], (a, b, divergence))
        for t in x['probes']:
            if t <= divergence:
                assert x['stamps'][t] == y['stamps'][t], (a, b, t)
                identical(x['probes'][t], y['probes'][t], (a, b, t))


def samples(folder, train, tests, raw, probes):
    """Replay both probe types and the very next pre-update row, wherever present."""
    selected = np.array([0, 31, 32, 141, 255, PROBES-1])
    ids = np.concatenate((selected, selected+PROBES))
    model = Model(200, 0).double().eval()
    for n in STEPS:
        for j, saved in enumerate(load(folder/f'{n:05}.pt')):
            model.load_state_dict(saved['model'])
            label = f'{folder} after {n}, copy {j}'
            sample(model, tests[ids], probes[n][ids, :, j], label+' probes')
            if n < END:
                sample(model, train[n:n+1], raw[n:n+1, :, j], label+' next')


def audit_order(root, order, data, inherited_state, sources):
    initial, cutoff, permutation, lookup = inherited_state
    train, tests = lookup[data['train']], lookup[data['tests']]
    arms, traces = {}, {}
    hard = None
    for arm in ARMS:
        folder = root/order/arm
        manifest = marks(folder, order, arm)
        sources.add(manifest['source'])
        check(manifest, dict(threshold=cutoff, permutation=permutation), str(folder))
        copies = 1 if arm == 'Single' else 2
        online = losses(np.load(folder/'online.npy'), (END, 128, copies))
        observed = np.load(folder/'choices.npy')
        expected = assignments(arm, online, cutoff, hard)
        identical(observed, expected, (order, arm, 'assignments'))
        if arm == 'Hard':
            hard = expected
        probes = {n: losses(np.load(folder/f'test_{n:05}.npy'), (2*PROBES, 128, copies))
                  for n in STEPS}
        stamps = manifest['fingerprints']
        clocks(initial, observed, stamps, copies, probes)
        samples(folder, train, tests, online, probes)
        for j in range(copies):
            traces[arm, j] = dict(updates=observed == j, raw=online[:, :, j],
                                  stamps={t: one(stamps[str(t)], j) for t in STEPS},
                                  probes={t: z[:, :, j] for t, z in probes.items()})
        arms[arm] = measure(online, probes, observed, data['reverse'])
        print(order, arm, 'verified decisions, optimizer steps and FP64 samples', flush=True)
    common_history(traces)
    return dict(arms=arms, gates=gates(arms))


def verify(base, single, previous, out):
    pin(previous/'summary.json', F120)
    prior = read(previous/'summary.json')
    material = np.load(previous/'material.npy')
    data, hashes = inputs(base, prior, material, out)
    summary = read(out/'summary.json')
    assert set(summary) == set(ORDERS)
    sources = set()
    for order in ORDERS:
        saved = inherited(single, previous, prior, material, hashes, order)
        measured = audit_order(out, order, data, saved, sources)
        progress.exact_fields(summary[order], measured, order)
        print(order, 'verified every period, probe, cost and gate', measured['gates'])
    assert len(sources) == 1
    print('All arms start at the pinned F111 models. F120 maps and thresholds verified.')


def same_data(left, right):
    a, b = archive(left/'data.npz'), archive(right/'data.npz')
    assert set(a) == set(b) == {'train', 'tests', 'reverse'}
    for name in a:
        identical(a[name], b[name], name)
    assert (left/'data.json').read_bytes() == (right/'data.json').read_bytes()


def compare(left, right):
    """Ignore serialization metadata in PyTorch archives, never the actual tensors."""
    assert left.resolve() != right.resolve()
    same_data(left, right)
    revisions = [set(), set()]
    for order in ORDERS:
        for arm in ARMS:
            a, b = left/order/arm, right/order/arm
            meta = []
            for i, folder in enumerate((a, b)):
                state = marks(folder, order, arm)
                revisions[i].add(state.pop('source'))
                meta.append(json.dumps(state, sort_keys=True, allow_nan=False))
            assert meta[0] == meta[1], (order, arm, 'logical state')
            for path in sorted(a.glob('*.npy')):
                identical(np.load(path), np.load(b/path.name), path)
            print(order, arm, 'logical checkpoints, arrays and metadata matched')
    assert all(len(s) == 1 for s in revisions)
    assert (left/'summary.json').read_bytes() == (right/'summary.json').read_bytes()
    print('Data and summary matched exactly. Only source revision may differ in logical states.')


def main():
    if not __debug__:
        raise RuntimeError('Verification requires assertions')
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('paths', type=Path, nargs='+')
    args = parser.parse_args()
    if len(args.paths) != (2 if args.compare else 4):
        parser.error('Supply BASE SINGLE MAP OUT or --compare OUT REPEAT')
    (compare if args.compare else verify)(*args.paths)


if __name__ == '__main__':
    main()
