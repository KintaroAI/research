"""CPU audit of F98. Replay decisions from saved pre-update losses, without training."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

# Explicit transition matrices in the independent F96 auditor. No experiment imports.
from verify_early_branch import OLD, close, compare, forecast, losses, merge, require, score, split

LIMIT = .03
POLICIES = ('incoming', 'exam')
ARMS = ('share', 'store', 'reference', *POLICIES)
SKILLS = ('S', 'G')
TESTS = (*OLD, 'H')
# F96's S control started on the first reserved rows after its 7,152 paired updates.
S_RETURN = 'ddfdb006d6dee2aefa8e2dbd0b67113bd337e241d83254ffb7411e8edd5eba63'


def start(base, order):
    with np.load(base / f'{order}-prefix.npz') as trace:
        bits = losses(trace, 'bits', (8176, 128, 2))
        _, w = forecast(bits[:7152], np.array([.5, .5]))
        close(trace['earlier'], w[-1], 'F96 starting probabilities')
        winner = bits[:7152].sum(1).argmin(1)
        steps = np.bincount(winner, minlength=2) + [6160, 0]
        return w[-1].copy(), steps


def canonical_rows(out, meta):
    with np.load(out / 'SG-plain-40.npz') as data:
        g = np.vstack([data['rows'][:40], data['return_G']])
        h = data['rows'][40:]
        s = data['return_S']
    for key, rows in [('G', g), ('H', h)]:
        require(sha256(rows.tobytes()).hexdigest() == meta[key]['shuffled'], key + ' input digest')
    require(sha256(s.tobytes()).hexdigest() == S_RETURN, 'Reserved F96 S rows')
    targets = np.vstack([s, g, h])[:, 1:]
    require(targets.shape == (616, 128) and np.unique(targets, axis=0).shape == targets.shape,
            'Duplicated training or return excerpt')
    return g, h, s


def check_rows(data, item, g, h, s):
    rows = data['rows']
    n = item['prefix']
    require(sha256(rows.tobytes()).hexdigest() == item['rows'], 'Stream digest')
    np.testing.assert_array_equal(data['return_S'], s)
    np.testing.assert_array_equal(data['return_G'], g[40:])
    np.testing.assert_array_equal(rows[:n], g[:n])
    if item['change'] == 'io':
        raw = h.tobytes().translate(bytes.maketrans(b'io', b'oi'))
        h = np.frombuffer(raw, np.uint8).reshape(512, 129)
    elif item['change'] == 'repeat':
        h = h.copy()
        h[:, :33] = ord('z')
        for name, value in data.items():
            if name.endswith('_H'):
                prefix = value.reshape(512, 128, -1)[:, :32]
                require((prefix == prefix[0]).all(), name + ' inconsistent repeated prefix')
    np.testing.assert_array_equal(rows[n:], h, err_msg='Transformed H rows')


def pieces(loss):
    row = loss.reshape(-1, 128)
    return [row[:, :32].mean(), row[:, 32:].mean()]


def probes(data, prefix, n, expected, parts=None):
    require(set(expected) == set(TESTS), prefix + ' probe set')
    means = {}
    for test in TESTS:
        rows = 256 if test.startswith('end-') else 512
        raw = losses(data, prefix + test, (rows * 128, n))
        cost, _ = forecast(raw, np.full(n, 1 / n))
        means[test] = cost.mean()
        close(expected[test], means[test], prefix + test)
        if test == 'H' and parts is not None:
            close(parts, pieces(cost), prefix + 'H prefix and remainder')
    return means


def returns(bits, prior):
    # Each row is an alternative first return from the same state.
    return np.array([score(row, prior) for row in bits])


def moving(parent):
    return [2 if i == parent else i for i in range(2)]


def samples(rows, generated):
    """Draw order and target alignment can be checked where histories coincide."""
    require(rows.shape == (2, 64, 129) and (rows[:, :, 0] == 32).all() and
            np.isin(rows, [32, *range(97, 123)]).all(), 'Generated alphabet')
    draws = np.random.default_rng(2931).random((128, 64))
    costs = generated.reshape(128, 128, 3)
    rows = rows.reshape(128, 129)
    for t, draw in enumerate(draws):
        _, group = np.unique(rows[:, :t + 1], axis=0, return_inverse=True)
        if group.max() == len(rows) - 1:
            break
        for ix, letter in zip(group.reshape(2, 64), rows[:, t + 1].reshape(2, 64), strict=True):
            order = np.lexsort((draw, ix))
            require(((np.diff(ix[order]) != 0) |
                     (letter[order[:-1]] <= letter[order[1:]])).all(), 'Generated draw order')
        _, first, inv = np.unique(rows[:, :t + 2], axis=0, return_index=True, return_inverse=True)
        np.testing.assert_array_equal(costs[:, t], costs[first[inv.ravel()], t],
                                      err_msg='Generated prefix alignment')


def decision(data, arm, trial, at, parent, raw, costs, priors):
    require((trial['at'], trial['parent']) == (at, parent), arm + ' trial start')
    # Replay the window without the copy from the actual prior 16 excerpts in.
    recent = raw[at + 16:at + 32]
    recent = compare(recent, priors[at + 16, 0], parent, trial['recent'])
    gain = recent['without_copy'] - costs[at + 16:at + 32].mean()
    close(trial['copy_gain'], gain, arm + ' incoming advantage')

    generated = losses(data, f'{arm}_gen{at}', (2, 8192, 3))
    samples(data[f'{arm}_samples{at}'], generated)
    prior = split(np.array([.5, .5]), parent)
    scores = [compare(g, prior, parent, r)
              for g, r in zip(generated, trial['generated'], strict=True)]
    exam = max(g['without_parent'] - g['all'] for g in scores)
    close(trial['gen_gain'], exam, arm + ' generated advantage')
    action = 'release' if gain <= LIMIT else 'keep'
    if arm == 'exam' and gain > LIMIT and exam <= LIMIT:
        action = 'replace'
    require(action == trial['action'], f'{arm} action at {at + 32}')
    probes(data, f'{arm}_at{at + 32}_', 3, trial['probes'])
    return action


def stream(data, arm, item, prefix, prior, steps):
    """Run the precommitted clock, including release and re-selection at the same boundary."""
    rows = prefix + 512
    raw = losses(data, arm + '_bits', (rows, 128, 3))
    costs = np.zeros((rows, 128))
    priors = np.zeros_like(raw)
    pair = np.empty((rows, 128, 2))
    selected = np.empty(rows, dtype=int)
    clocks = steps.copy()

    def segment(begin, end, state, parent=None):
        n = len(state)
        block = raw[begin:end]
        require(not block[..., n:].any(), arm + ' nonzero padding')
        columns = moving(parent)
        pair[begin:end] = block[..., columns]
        winner = pair[begin:end].mean(1).argmin(1)
        clocks[:] += np.bincount(winner, minlength=2)
        selected[begin:end] = np.array(columns)[winner]
        loss, weights = forecast(block[..., :n], state)
        costs[begin:end] = loss.reshape(-1, 128)
        priors[begin:end, :, :n] = weights[:-1].reshape(-1, 128, n)
        return weights[-1]

    at = 32 - 7152 % 32
    prior = segment(0, at, prior)
    parent = int(pair[at - 4:at].mean((0, 1)).argmin())
    frozen_clock = clocks[parent]
    discarded = 0
    first_release = rows
    if arm == 'share':
        parent = None
    elif arm == 'store':
        prior = segment(at, 112, prior)
        at = 112
        prior = split(prior, parent)
    elif arm == 'reference':
        prior = split(prior, parent)
    else:
        trials = item['trials']
        for i in range(3):
            require(i < len(trials), arm + ' missing trial')
            parent = int(pair[at - 4:at].mean((0, 1)).argmin())
            frozen_clock = clocks[parent]
            np.testing.assert_array_equal(raw[at, :, 2], raw[at, :, parent],
                                          err_msg=arm + ' clone mismatch')
            prior = segment(at, at + 32, split(prior, parent), parent)
            action = decision(data, arm, trials[i], at, parent, raw, costs, priors)
            at += 32
            count = int((selected[at - 32:at] == 2).sum())
            require(trials[i]['copy_updates'] == count, arm + ' copy update count')
            if action == 'keep':
                break
            if action == 'release':
                discarded += count
                clocks[parent] -= count
                first_release = min(first_release, at)
            prior = merge(prior, parent)
            parent = None
        require(len(trials) == i + 1, arm + ' extra trial')

    prior = segment(at, rows, prior, parent)
    np.testing.assert_array_equal(data[arm + '_choice'], selected, err_msg=arm + ' winner')
    close(data[arm + '_prior'], priors, arm + ' forecast weights')
    close(data[arm + '_online'], costs, arm + ' forecast losses')
    close(data[arm + '_next'], prior, arm + ' return prior')
    close(item['online'], costs[prefix:].mean(), arm + ' incoming H')
    close(item['online_parts'], pieces(costs[prefix:]), arm + ' incoming parts')
    require(item['kept'] == (parent is not None) and item['parent'] == parent, arm + ' capacity')
    if parent is not None:
        clocks = np.append(clocks, clocks[parent])
        clocks[parent] = frozen_clock
    np.testing.assert_array_equal(item['state']['steps'], clocks, err_msg=arm + ' optimizer steps')
    exams = len(item['trials']) if arm == 'exam' else 0
    require(item['discarded'] == discarded and item['forecasts'] == np.count_nonzero(priors)
            and item['generated_targets'] == 16384 * exams and item['exam_forecasts'] == 49152 * exams,
            arm + ' costs')
    return pair, first_release, parent, prior


def old_cost(probe, initial):
    return max(probe[k] - initial[k] for k in OLD)


def matched(data, arm, parent, unchanged):
    """The controls change which models vote. Moving predictors agree until rollback."""
    def same(a, b, label):
        np.testing.assert_array_equal(a, b, err_msg=arm + ' ' + label)

    if arm in POLICIES:
        same(data[arm + '_bits'][:48], data['reference_bits'][:48], 'first trial')
    if arm == 'store':
        same(data['store_bits'][112:], data['reference_bits'][112:], 'active backup')
    for suffix in [*('_test_' + k for k in TESTS), *('_ret_' + k for k in SKILLS)]:
        raw = data[arm + suffix]
        if arm == 'store':
            same(raw, data['reference' + suffix], suffix)
        if unchanged:
            same(raw[..., moving(parent)], data['share' + suffix], suffix)


def matched_trials(data, arms):
    """Both policies have identical inputs through the first action that differs."""
    def same(key, until=None):
        np.testing.assert_array_equal(data['incoming_' + key][:until], data['exam_' + key][:until],
                                      err_msg='Policy comparison ' + key)

    for left, right in zip(*(arms[k]['trials'] for k in POLICIES), strict=True):
        at = left['at']
        same(f'samples{at}')
        same(f'gen{at}')
        if left['action'] != right['action']:
            same('bits', at + 32)
            return
    same('bits')
    require(arms['incoming']['state'] == arms['exam']['state'], 'Same actions, different states')


def check_case(data, item, start_prior, steps):
    prefix = item['prefix']
    close(data['prior'], start_prior, 'Starting probabilities')
    initial = probes(data, 'initial_', 2, item['initial'])
    arms = item['arms']
    require(set(arms) == set(ARMS), 'Unexpected policies')
    benefit = {}
    measured = {}
    for arm in ARMS:
        record = arms[arm]
        pair, stop, parent, prior = stream(data, arm, record, prefix, start_prior, steps)
        if arm == 'share':
            shared = pair
        else:
            np.testing.assert_array_equal(pair[:stop], shared[:stop], err_msg=arm + ' matched pair')
            matched(data, arm, parent, stop == len(pair))
            if stop == len(pair):
                for key, values in arms['share']['state'].items():
                    require([record['state'][key][i] for i in moving(parent)] == values,
                            arm + ' final moving ' + key)
        for trial in record['trials']:
            # The first backup is the one in Reference. The last kept one is still deployed.
            frozen = trial['parent']
            if trial['at'] == 16 or trial['action'] == 'keep':
                source = 'reference' if trial['at'] == 16 else arm
                for test in TESTS:
                    before = data[f"{arm}_at{trial['at'] + 32}_{test}"][:, frozen]
                    after = data[f'{source}_test_{test}'][:, frozen]
                    np.testing.assert_array_equal(before, after, err_msg='Frozen probe ' + test)
        test = probes(data, arm + '_test_', len(prior), record['probes'], record['test_parts'])
        mean = {}
        for key in SKILLS:
            raw = losses(data, f'{arm}_ret_{key}', (32, 128, len(prior)))
            all_rows = returns(raw, prior)
            mean[key] = all_rows.mean()
            close(record['returns'][key], mean[key], arm + ' return ' + key)
            if arm == 'reference':
                access = record['access'][key]
                close(access['all'], mean[key], key + ' reference')
                for label, drop, stay in [('parent', parent, 2), ('copy', 2, parent)]:
                    fixed = raw.copy()
                    fixed[..., drop] = raw[..., stay]
                    two = returns(fixed[..., :2], merge(prior, parent)).mean()
                    substitute = returns(fixed, prior).mean()
                    close(access[label], raw[..., drop].mean(), key + ' standalone ' + label)
                    close(access['without_' + label], two, key + ' without ' + label)
                    close(access['replace_' + label], substitute, key + ' fixed slots ' + label)
                    if label == 'parent':
                        benefit[key] = two - mean[key]
                close(item['benefit'][key], benefit[key], key + ' parent benefit')
        measured[arm] = old_cost(test, initial), test['H'], mean
        close(record['old'], measured[arm][0], arm + ' old cost')

    matched_trials(data, arms)
    require(arms['store']['state'] == arms['reference']['state'], 'Stored sibling state')

    useful = max(benefit.values()) > LIMIT
    shared_old, shared_new, _ = measured['share']
    benign = shared_old <= LIMIT and initial['H'] - shared_new > LIMIT
    require(item['useful'] == useful and item['benign'] == benign, 'Case labels')
    result = {}
    for arm in POLICIES:
        old, new, mean = measured[arm]
        gaps = dict(old=old, new=new - shared_new,
                    online=arms[arm]['online'] - arms['share']['online'])
        gaps.update({k: mean[k] - measured['store'][2][k] for k in SKILLS})
        for key, gap in gaps.items():
            close(arms[arm]['gaps'][key], gap, arm + ' gap ' + key)
        ok = max(gaps.values()) <= LIMIT and not (benign and arms[arm]['kept'])
        require(item['passed'][arm] == ok, arm + ' policy verdict')
        positive = arms[arm]['trials'][0]['action'] == 'keep'
        result[arm] = ('TP' if useful else 'FP') if positive else ('FN' if useful else 'TN')
    return result


def verify(base, out):
    summary = json.loads((out / 'summary.json').read_text())
    script = sha256(Path(__file__).with_name('rolling_backup.py').read_bytes()).hexdigest()
    require(summary['script'] == script and summary['seed'] == 2701 and summary['draw'] == 2931,
            'F98 source or seeds')
    for order in ('SG', 'GS'):
        for name in (order + '-prefix.npz', order + '-earlier.pt'):
            require(sha256((base / name).read_bytes()).hexdigest() == summary['base'][name], name)
    cases = summary['cases']
    require(len(cases) == 12, 'Expected 12 paired cases')
    canonical = canonical_rows(out, summary['data'])
    tally = {arm: Counter() for arm in POLICIES}
    for order in ('SG', 'GS'):
        prior, steps = start(base, order)
        for prefix in (20, 40):
            for change in ('plain', 'io', 'repeat'):
                key = f'{order}-{change}-{prefix}'
                item = cases[key]
                require(item['script'] == script and item == json.loads((out / (key + '.json')).read_text()),
                        key + ' source or summary')
                require((item['order'], item['change'], item['prefix']) == (order, change, prefix),
                        key + ' metadata')
                with np.load(out / (key + '.npz'), allow_pickle=False) as saved:
                    data = dict(saved)
                    check_rows(data, item, *canonical)
                    result = check_case(data, item, prior, steps)
                for arm, verdict in result.items():
                    tally[arm][verdict] += 1
                    tally[arm]['passed'] += int(item['passed'][arm])
                print(key, result, flush=True)
    for arm, counts in tally.items():
        print(arm, dict(counts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    verify(args.base, args.out)
