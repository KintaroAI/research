"""Read-only F108 self-audit using independent F105 and F106 replay routines."""
import argparse
import json
from pathlib import Path

import numpy as np

import verify_earlier as old
from verify_patience import score, close

MATCH = 'bd20977fad53264aaf89e9f5149949ede57ec8431e8fec5c0efc70f93fc92bc2'
PAIRS = [('fixed', 'clock'), ('lag', 'lag_all'), ('recent', 'recent_all')]


def forward(bits):
    """Accumulate unnormalized transition matrices for every possible prefix.

    Each of the three rows tracks one possible initial expert. Even prefixes
    end with the backup off, odd prefixes with it on. On entering the first
    block we already allow all three initial experts.
    """
    merge = np.array([[1., 0., 0.], [0., 1., 0.], [1., 0., 0.]])
    split = np.array([[.5, 0., .5], [0., 1., 0.], [.5, 0., .5]])
    two = np.array([[255., 1., 0.], [1., 255., 0.], [0., 0., 0.]])/256
    three = (509.*np.eye(3)+np.ones((3, 3)))/512
    histories = np.eye(3)[None]
    for t in range(0, len(bits), 8):
        pair, trio = merge.copy(), np.eye(3)
        for prediction in 2.**(-bits[t:t+8]):
            pair = (pair*prediction) @ two
            trio = (trio*prediction) @ three
        paid = histories @ trio
        if t:
            paid[::2] = histories[::2] @ (split @ trio)
        histories = np.stack((histories @ pair, paid), axis=1).reshape(-1, 3, 3)
    values = histories.sum(axis=2)
    assert np.isfinite(values).all() and (values > 0).all()
    return values


def hindsight_audit(rows, priors, measured, always):
    """Check optimality by forward propagation, including the common mask candidates."""
    masks = np.unpackbits(np.arange(65536, dtype='>u2').view(np.uint8)).reshape(-1, 16)
    frame = (masks.reshape(-1, 4, 4).sum(-1) == 2).all(-1)
    fixed = masks.sum(1) == 8
    relaxed = masks.sum(1) <= 8
    assert (frame.sum(), fixed.sum(), relaxed.sum()) == (1296, 12870, 39203)
    weights = np.array([(x, y, z) if z else (x/2, y, x/2) for x, y, z in priors])
    common = measured['common']
    assert frame[common]
    candidates = np.zeros(frame.sum())
    for i, bits in enumerate(rows):
        values = forward(bits)
        costs = -np.log2(weights @ values.T)/128
        candidates += costs[:, frame].sum(0)
        close(costs[:, common], np.array(measured['common_loss'])[:, i])
        for k, eligible in [('framed', frame), ('flexible', fixed)]:
            selection = np.array(measured[k+'_mask'])[:, i]
            assert eligible[selection].all()
            best = costs[:, eligible].min(1)
            close(best, np.array(measured[k+'_loss'])[:, i])
            close(best, costs[np.arange(4), selection])
            # Direct normalized replay as a check on both matrix calculations.
            for prior, code, value in zip(priors, selection, best, strict=True):
                loss, _ = score(bits, prior, masks[code].astype(bool))
                close(loss.mean(), value)
        code, expert = measured['free_mask'][i], measured['free_start'][i]
        assert relaxed[code] and 0 <= expert < 3
        optimum = -np.log2(values[relaxed].max())/128
        close(optimum, measured['free_loss'][i])
        close(optimum, -np.log2(values[code, expert])/128)
    for method in ('common', 'framed', 'flexible', 'free'):
        close(np.mean(measured[method+'_loss']) - always.mean(), measured['gaps'][method])
    return candidates


def audit_every(measured, case, raw, controls, original, parent):
    """Recompute unconditional scores with the separately checked F106 decisions."""
    online = raw['reference_bits']
    _, pair = score(online[:16].reshape(-1, 3), (*raw['prior'], 0.), np.zeros(256, bool))
    start = pair[parent], pair[1-parent], 0.
    order = [2, 1-parent, parent]
    bits = online[16:].reshape(-1, 3)[:, order]
    rows = {'G': raw['reference_ret_G'], 'S': raw['reference_ret_S'],
            'H': raw['reference_test_H'][:4096].reshape(32, 128, 3)}
    passages = {}
    for checked, every in PAIRS:
        for src in old.SOURCES:
            for field in ('paid', 'vote', 'loss'):
                key = checked+'_'+src+'_'+field
                np.testing.assert_array_equal(measured[key], original[key])
        for i in range(4):
            vote = original[checked+'_online_paid'][i]
            loss, prior = score(bits, start, vote)
            close(loss, measured[every+'_online_loss'][i])
            close(prior, measured[every+'_prior'][i])
            for k, group in rows.items():
                for j, row in enumerate(group):
                    mask = original[checked+'_'+k+'_paid'][i, j]
                    close(score(row[:, order], prior, mask)[0], measured[every+'_'+k+'_loss'][i, j])
        for key in (checked, every):
            passages[key] = measured[key+'_G_loss'].mean(axis=(0, 2))
        item = case[every]
        gaps = {}
        for src in old.SOURCES:
            n = 65536 if src == 'online' else 128
            mask = original[checked+'_'+src+'_paid'][..., -n//8:]
            assert (mask.reshape(-1, 4).sum(1) == 2).all()
            trace = measured[every+'_'+src+'_loss'][..., -n:]
            baseline = controls['always_'+('' if src == 'online' else src+'_')+'cost'][..., -n:]
            metrics = item['scores'][src]
            assert metrics['paid'] == metrics['votes'] == trace.size//2
            for key in ('advanced', 'advanced_wins'):
                assert metrics[key] == case[checked]['scores'][src][key]
            gaps[src] = trace.mean()-baseline.mean()
            close(gaps[src], metrics['gap'])
            close(trace.reshape(4, -1).mean(1)-baseline.mean(), metrics['phases'])
            cuts = [n] if src == 'online' else [8, 32, 64, 128]
            close([trace[..., :k].mean() for k in cuts], metrics['costs'])
            if src == 'G':
                delay = np.where(mask, np.arange(16), 16).min(-1)*8
                close(delay, item['first_paid'])
                close(delay, item['first_vote'])
                before = np.arange(128) < delay[..., None]
                active = mask.repeat(8, -1)
                later = ~before & ~active
                assert later.any(-1).sum() == item['interrupted']
                excess = trace-baseline
                close([excess[part].sum()/trace.size for part in (before, active, later)]+[0.],
                      item['parts'])
        assert item['passed'] == (max(gaps.values()) <= .03)
    return passages, rows['G'][:, :, order]


def verify(source, control, match, out):
    if not __debug__:
        raise RuntimeError('Run without Python optimization')
    raw = old.archive(source, old.F98)
    f100 = old.archive(control, old.F100)
    f106 = old.archive(match, MATCH)
    prior = json.loads(f106('summary.json').read_text())
    configurations = json.loads(raw('summary.json').read_text())
    report = json.loads((out/'summary.json').read_text())
    future = json.loads((out/'hindsight.json').read_text())
    assert (report['source'], report['control'], report['match']) == (old.F98, old.F100, MATCH)
    assert configurations['seed'] == report['seed'] == 2701
    assert report['cuts'] == [8, 32, 64, 128] and report['phases'] == [0, 8, 16, 24]
    for k in ('every_vote.py', 'access_backup.py', 'backup_patience.py', 'earlier_checks.py'):
        assert report['files'][k] == old.digest(Path(__file__).with_name(k))
    assert future['script'] == old.digest(Path(__file__).with_name('vote_hindsight.py'))
    assert future['run'] == old.digest(out/'summary.json') and future['evaluator_only'] is True
    assert future['counts'] == [1296, 12870, 39203]
    cases = report['cases']
    assert cases.keys() == prior['cases'].keys() == configurations['cases'].keys()
    assert len(cases) == 12
    swaps = [k for k in cases if '-io-' in k]
    assert len(swaps) == 4 and set(swaps) == set(future['cases'])
    candidates = np.zeros(1296)
    returns = []
    for name, case in cases.items():
        config = configurations['cases'][name]
        parent = config['arms']['reference']['parent']
        assert case['change'] == config['change']
        assert all(case[k] == v for k, v in prior['cases'][name].items())
        with (np.load(raw(name+'.npz')) as z, np.load(f100('backup/'+name+'.npz')) as table,
              np.load(f106('traces/'+name+'.npz')) as prev, np.load(out/'traces'/(name+'.npz')) as saved):
            original, results = dict(prev), dict(saved)
            old.audit(z, table, original, case, parent, config['prefix'])
            passage, rows = audit_every(results, case, z, table, original, parent)
            if name in swaps:
                returns.append(passage)
                evidence = dict(future['cases'][name], common=future['common_mask'])
                candidates += hindsight_audit(rows, results['recent_all_prior'], evidence,
                                               table['always_G_cost'])
        print('Verified', name)
    common = np.mean([future['cases'][k]['common_loss'] for k in swaps])
    close(common, candidates.min()/512)
    scores = {}
    totals = report['totals']
    for a, row in totals.items():
        close(np.mean([r[a] for r in returns], axis=0), row['passages'])
        scores[a] = np.mean(row['passages'])
        close(scores[a], row['costs'][-1])
        if a in prior['totals']:
            assert all(row[k] == v for k, v in prior['totals'][a].items())
        else:
            assert sum(c[a]['passed'] for c in cases.values()) == row['passed']
            conflict = [cases[k][a] for k in swaps]
            for key in ('costs', 'phases'):
                close(np.mean([c['scores']['G'][key] for c in conflict], axis=0), row[key])
            close(np.mean([c['parts'] for c in conflict], axis=0), row['parts'])
            waits = np.stack([c['first_vote'] for c in conflict])
            close(waits.mean(), row['wait'])
            close(waits.mean(), row['check_wait'])
            assert (waits == 0).sum() == row['immediate'] and row['misses'] == 0
            assert sum(c['interrupted'] for c in conflict) == row['interrupted']
            for dst, src, group in [('online', 'online', cases), ('swap_G', 'G', swaps)]:
                for key, val in row[dst].items():
                    assert sum(cases[k][a]['scores'][src][key] for k in group) == val
        print(a, row['passed'], 'passed, G', scores[a])
    timing = scores['recent_all'] < min(scores['lag_all'], scores['clock'])
    adopt = timing and scores['recent_all'] < scores['recent'] and totals['recent_all']['passed'] == 12
    assert timing == report['timing'] and adopt == report['adopt']
    print('Checked all 12 histories, all schedules and offsets, 128 exhaustive searches and the common mask.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'control', 'match', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    verify(**vars(parser.parse_args()))
