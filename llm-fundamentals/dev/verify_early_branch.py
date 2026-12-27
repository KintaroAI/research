"""Independent F96 CPU audit from the open F64 history and saved F96 losses.

Use explicit transition probabilities after each forecast. No training, inference,
experiment modules or evaluation text are needed.
"""
import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np


TIMES = (16, 32, 64, 128)
OLD = ('old-S', 'old-G', 'end-S', 'end-G')
LIMIT = .03
# First G excerpt in F89's open 2701-{order}-live.npz, "losses" row 0.
# The alarm arm for a/e has an unchanged third learner and the same two moving
# learners. Their order in F89 was parent, other, copy for SG and other, parent,
# copy for GS. The moving pair is in F64 slot order here.
G_RETURN = {
    'SG': [2.7279944482484386, 2.6896749010163226],
    'GS': [2.499371818980911, 2.7919153978538525],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, where):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=False,
                               err_msg=where)


def losses(data, name, shape):
    x = data[name]
    require(x.shape == shape and x.dtype == np.float64, f'{name} shape or units')
    require(np.isfinite(x).all() and x.min() >= 0, f'{name} invalid loss')
    return x


def forecast(bits, prior):
    """Return per-target losses and all priors, including the next unused one."""
    n = len(prior)
    require(n in (2, 3) and bits.shape[-1] == n, 'Mismatched predictor count')
    require(min(prior) > 0 and abs(sum(prior) - 1) < 1e-12, 'Invalid initial prior')
    likelihood = np.exp2(-bits.reshape(-1, n))
    costs = np.empty(len(likelihood))
    weight = np.empty((len(costs) + 1, n))
    weight[0] = prior
    if n == 2:
        a, b = prior.tolist()
        for i, (u, v) in enumerate(likelihood.tolist()):
            x, y = a * u, b * v
            evidence = x + y
            costs[i] = -math.log2(evidence)
            a = (255 * x + y) / (256 * evidence)
            b = (x + 255 * y) / (256 * evidence)
            weight[i + 1] = a, b
    else:
        a, b, c = prior.tolist()
        for i, (u, v, w) in enumerate(likelihood.tolist()):
            x, y, z = a * u, b * v, c * w
            evidence = x + y + z
            costs[i] = -math.log2(evidence)
            a = (510 * x + y + z) / (512 * evidence)
            b = (x + 510 * y + z) / (512 * evidence)
            c = (x + y + 510 * z) / (512 * evidence)
            weight[i + 1] = a, b, c
    require(np.isfinite(costs).all() and weight.min() > 0, 'Invalid forecast')
    close(weight.sum(1), 1., 'Forecast mass')
    return costs, weight


def score(bits, prior):
    return forecast(bits, prior)[0].mean()


def split(prior, parent):
    result = np.append(prior, prior[parent] / 2)
    result[parent] /= 2
    return result


def merge(prior, parent):
    result = prior[:2].copy()
    result[parent] += prior[2]
    return result


def compare(bits, prior, parent, record, saved=None):
    """Use original learner order for both two-way routes, even if slot 0 went."""
    def mean(key, raw, start, reverse=False):
        costs, priors = forecast(raw, start)
        if saved is not None:
            close(saved['return_loss_' + key], costs, key + ' return losses')
            # The archive omits the dropped column. Swapping 0 for 2 reverses our
            # order relative to that convention.
            expected = priors[:-1, ::-1] if reverse else priors[:-1]
            close(saved['return_prior_' + key], expected, key + ' return priors')
        return costs.mean()

    bits = bits.reshape(-1, 3)
    values = dict(all=mean('all', bits, prior))
    for label, drop, stay in (('parent', parent, 2), ('copy', 2, parent)):
        substitute = bits.copy()
        substitute[:, drop] = bits[:, stay]
        values[label] = bits[:, drop].mean()
        key = 'without_' + label
        values[key] = mean(key, substitute[:, :2], merge(prior, parent), drop == 0)
        key = 'replace_' + label
        values[key] = mean(key, substitute, prior)
    for key, expected in values.items():
        close(record[key], expected, key)
    return values


def decide(incoming, generated, mode='without_', cutoff=LIMIT):
    if incoming[mode + 'copy'] - incoming['all'] <= LIMIT:
        return 'release'
    if any(g[mode + 'parent'] - g['all'] > cutoff for g in generated):
        return 'keep'
    return 'replace'


def alarm(history, pair):
    values = np.r_[history, pair.min(1)]
    windows = np.lib.stride_tricks.sliding_window_view(values, 132)
    recent, past = windows[:, -4:], windows[:, :128]
    delta = recent.mean(1) - past.mean(1)
    high = (delta > .1) & (delta > 3 * past.std(1))
    full = np.lib.stride_tricks.sliding_window_view(high, 4).all(1)
    # First possible complete streak ends at paired observation 135.
    hits = np.flatnonzero(full) + 135 - len(history)
    require(not len(hits) or hits[0] > 0, 'Alarm before continuation')
    return int(hits[0]) if len(hits) else None


def probes(data, prefix, tests, n, record):
    require(set(record) == set(tests), f'{prefix} probe set')
    raw = {}
    for name in tests:
        rows = 256 if name.startswith('end-') else 512
        raw[name] = losses(data, prefix + name, (rows * 128, n))
        close(record[name], score(raw[name], np.full(n, 1 / n)), prefix + name)
    return raw


def steps(initial, recipients):
    updates = np.bincount(recipients, minlength=len(initial))
    return (np.asarray(initial) + updates).tolist()


def check_return(record, values, w):
    gap = values['all'] - values['parent']
    bound = (-math.log2(w) - 127 * math.log2(255 / 256)) / 128
    require(gap <= bound + 1e-12, 'Return exceeds always-parent bound')
    for route in ('without_parent', 'replace_parent'):
        a, b = values[route] - values['parent'], values[route] - values['all']
        eligible = a > LIMIT
        flag = eligible and b <= LIMIT and gap > LIMIT
        item = record['access'][route]
        close([item['A'], item['B'], item['gap']], [a, b, gap], route)
        require(item['eligible'] == eligible and item['flag'] == flag, 'Access flag')


def sample_alignment(samples, generated):
    """Check repeated prefixes, where sampling and scoring have testable constraints."""
    draws = np.random.default_rng(2915).random((128, 64))
    rows = samples.reshape(128, 129)
    scores = generated.reshape(128, 128, 3)
    for t, draw in enumerate(draws):
        context = rows[:, :t + 1]
        _, groups = np.unique(context, axis=0, return_inverse=True)
        if len(set(groups.ravel())) == len(rows):
            break  # All longer contexts are also distinct.
        # Each generator used inverse CDF sampling with the same uniform draws.
        # With identical histories, ordered draws give ordered letters.
        for group, letter in zip(groups.reshape(2, 64), samples[:, :, t + 1], strict=True):
            ix = np.lexsort((draw, group))
            require(np.all((np.diff(group[ix]) != 0) | (letter[ix[1:]] >= letter[ix[:-1]])),
                    'Generated order disagrees with seed 2915')
        # Learners must assign equal scores to the same prefix plus target, even
        # when a different generator supplied the row or its continuation differs.
        _, first, inverse = np.unique(rows[:, :t + 2], axis=0,
                                      return_index=True, return_inverse=True)
        np.testing.assert_array_equal(scores[:, t], scores[first[inverse.ravel()], t],
                                      err_msg='Generated target alignment')


def check_fork(path, item, at, common, online, weights, tests, case):
    parent = int(common['bits'][at - 4:at].mean(axis=(0, 1)).argmin())
    require(item['at'] == at and item['parent'] == parent, f'{path} fork time or parent')
    require(set(item['points']) == set(map(str, TIMES)), f'{path} decision times')
    require(item['extra_predictions'] == 128 * (512 - at) and item['exam_samples'] == 16384,
            'Common trajectory forecast count')
    prefix = online[:128 * at]
    start = split(weights[len(prefix)], parent)
    with np.load(path, allow_pickle=False) as data:
        samples = data['samples']
        require(samples.shape == (2, 64, 129) and (samples[:, :, 0] == 32).all()
                and np.isin(samples, [32, *range(97, 123)]).all(), 'Generated letters')
        close(data['prior'], start, 'At split')
        bits = losses(data, 'bits', (512 - at, 128, 3))
        ret = losses(data, 'ret', (128, 3))
        # The copy occupies slot 2. The two moving learners must match ordinary sharing.
        moving = [2 if j == parent else j for j in range(2)]
        np.testing.assert_array_equal(bits[:, :, moving], common['bits'][at:])
        np.testing.assert_array_equal(bits[0, :, parent], bits[0, :, 2])
        np.testing.assert_array_equal(ret[:, moving], common['ret'])
        chosen = np.array(moving)[common['choice'][at:]]
        np.testing.assert_array_equal(data['choice'], chosen)
        source = item['source']
        initial = steps(case['origin']['steps'], common['choice'][:at])
        require(source['steps'] == initial + [initial[parent]], 'Copy optimizer clock')
        for field in ('models', 'optimizers', 'steps'):
            require(source[field][parent] == source[field][2], 'Copy starts differently')
            end = item['final']['state'][field]
            require([end[j] for j in moving] == case['shared']['state'][field],
                    'Moving pair differs from ordinary learning')
            for point in [*item['points'].values(), item['final']]:
                require(point['state'][field][parent] == source[field][parent],
                        'Frozen parent changed')
        post, carried = forecast(bits, start)
        close(data['online'], post, 'Three-way target losses')
        close(data['priors'], carried, 'Three-way target priors')
        frozen = {}
        for time in TIMES:
            point = item['points'][str(time)]
            require(point['state']['steps'] == steps(source['steps'], chosen[:time]),
                    'Trial optimizer counts')
            key = f't{time}_'
            generated = losses(data, key + 'generated', (2, 8192, 3))
            sample_alignment(samples, generated)
            probe = probes(data, key, tests, 3, point['probes'])
            for name, trace in {**probe, 'generated': generated}.items():
                column = trace[..., parent]
                if time == TIMES[0]:
                    frozen[name] = column.copy()
                np.testing.assert_array_equal(column, frozen[name], err_msg='Frozen ' + name)
            gen = [compare(x, split(np.array([.5, .5]), parent), parent, expected)
                   for x, expected in zip(generated, point['generated'], strict=True)]
            begin = time - 16
            inc = compare(bits[begin:time], carried[128 * begin], parent, point['incoming'])
            action = decide(inc, gen)
            require(point['action'] == action and point['fixed'] == decide(inc, gen, 'replace_')
                    and point['strict'] == decide(inc, gen, cutoff=.15), f'{path} choice at {time}')

        final = item['final']
        absolute = np.r_[prefix, post].mean()
        close(final['online'], absolute, 'Permanent online')
        compare(bits[-16:], carried[-2049], parent, final['incoming'])
        values = compare(ret, carried[-1], parent, final['return'], data)
        check_return(final, values, carried[-1, parent])
        last = probes(data, 'final_', tests, 3, final['probes'])
        for name in tests:
            np.testing.assert_array_equal(last[name][:, parent], frozen[name])
            np.testing.assert_array_equal(last[name][:, moving], common['final_' + name])
        deployed = item['deployed']
        point = item['points']['128']
        if point['action'] == 'keep':
            close(deployed['online'], absolute, 'Keep online')
            close(deployed['return'], values['all'], 'Keep return')
            require(deployed['probes'] == final['probes'], 'Keep probes')
            require(deployed['state'] == final['state'], 'Keep trajectory')
        else:
            # Include the three-way forecasts already paid for before the action.
            tail = losses(data, 'deployed_bits', (512 - at - 128, 128, 2))
            answer = losses(data, 'deployed_ret', (128, 2))
            expected = moving if point['action'] == 'replace' else [0, 1]
            np.testing.assert_array_equal(tail[0], bits[128][:, expected])
            np.testing.assert_array_equal(data['deployed_choice'], tail.mean(1).argmin(1))
            clocks = [point['state']['steps'][j] for j in expected]
            require(deployed['state']['steps'] == steps(clocks, data['deployed_choice']),
                    'Deployment optimizer counts')
            before = post[:128 * 128]
            after, priors = forecast(tail, merge(carried[len(before)], parent))
            close(data['deployed_priors'], priors, 'Carried after action')
            close(deployed['online'], np.r_[prefix, before, after].mean(), 'Deployed online')
            close(deployed['return'], score(answer, priors[-1]), 'Deployed return')
            final_pair = probes(data, 'deployed_', tests, 2, deployed['probes'])
            if point['action'] == 'replace':
                require(deployed['state'] == case['shared']['state'], 'Replacement trajectory')
                np.testing.assert_array_equal(tail, common['bits'][at + 128:])
                np.testing.assert_array_equal(answer, common['ret'])
                for name in tests:
                    np.testing.assert_array_equal(final_pair[name], common['final_' + name])


def check_case(out, order, case, item, history, prior, original, rows_seen):
    stem = f'{order}-{case}'
    tests = OLD if case == 'S' else OLD + ('H',)
    with np.load(out / (stem + '.npz'), allow_pickle=False) as data:
        rows, target = data['rows'], data['return_row']
        require(rows.shape == (512, 129) and target.shape == (129,), 'Expected open excerpts')
        require(len(np.unique(np.vstack([rows, target])[:, 1:], axis=0)) == 513,
                'Repeated continuation or return targets')
        for label, x in [(case, rows), ('return', target)]:
            require(np.isin(x, [32, *range(97, 123)]).all(), 'Unexpected symbol')
            digest = sha256(x.astype(np.uint8).tobytes()).hexdigest()
            require(rows_seen.setdefault(label, digest) == digest, 'Mismatched stream ' + label)
        bits = losses(data, 'bits', (512, 128, 2))
        ret = losses(data, 'ret', (128, 2))
        if case == 'ae':
            close(ret.mean(0), G_RETURN[order], 'F89 first G return')
        if stem == 'SG-S':
            # Visit 17 in SG is S. Both paths observe those first 64 excerpts
            # before F64 alternates to G and the control continues on S.
            with np.load(out / 'SG-prefix.npz', allow_pickle=False) as prefix:
                np.testing.assert_array_equal(bits[:64], prefix['bits'][7152:7216])
        pair = bits.mean(1)
        np.testing.assert_array_equal(data['choice'], pair.argmin(1))
        close(data['prior'], prior, stem + ' initial mass')
        online, weights = forecast(bits, prior)
        shared = item['shared']
        close(data['online'], online, 'Shared target losses')
        close(data['priors'], weights, 'Shared target priors')
        origin = item['origin']
        require(shared['state']['steps'] == steps(origin['steps'], data['choice']),
                'Ordinary optimizer counts')
        close(shared['online'], online.mean(), 'Shared online')
        close(shared['return'], score(ret, weights[-1]), 'Shared return')
        probes(data, 'initial_', tests, 2, item['initial'])
        probes(data, 'final_', tests, 2, shared['probes'])
        if case != 'S':
            for name in OLD:
                close(item['initial'][name], original[name]['routed'], name + ' F64 anchor')
        warning = alarm(history, pair)
        require(item['alarm'] == warning, stem + ' alarm time')
        expected = {f'p{phase}': (phase - len(history)) % 512 or 512 for phase in (0, 64)}
        if warning is not None:
            expected['alarm'] = warning
        require(set(item['forks']) == set(expected), stem + ' missing or spurious fork')
        for name, at in expected.items():
            path = out / f'{stem}-{name}.npz'
            check_fork(path, item['forks'][name], at, data, online, weights, tests, item)
        return len(expected)


def check_history(base, out, order, winner):
    with np.load(base / f'{order}-winner.npz', allow_pickle=False) as trace, \
            np.load(out / f'{order}-prefix.npz', allow_pickle=False) as prefix:
        bits = losses(prefix, 'bits', (8176, 128, 2))
        pair = bits.mean(1)
        close(pair[:, 0], trace['live'], 'F64 Live')
        close(pair[:, 1], trace['saved'], 'F64 Saved')
        np.testing.assert_array_equal(pair.argmin(1), trace['choice'])
        np.testing.assert_array_equal(prefix['hashes'], winner['hashes']['8192'])
        online, weights = forecast(bits, np.array([.5, .5]))
        close(online.reshape(-1, 128).mean(1), trace['routed'], 'F64 routed')
        close(prefix['prior'], weights[-1], 'F64 endpoint')
        close(prefix['earlier'], weights[7152 * 128], 'F64 S control')
        earlier_steps = steps([6160, 0], trace['choice'][:7152])
        return pair.min(1), weights[-1].copy(), weights[7152 * 128].copy(), earlier_steps


def outcomes(order, cases):
    """Check retention, acquisition and spare capacity. Charge misses as sharing."""
    def old_cost(case, scores):
        return max(scores[k] - case['initial'][k] for k in OLD)

    repeat = False
    passed = []
    for policy in ('alarm', 'p0', 'p64'):
        good = True
        for name, case in cases.items():
            fork = case['forks'].get(policy)
            if name in ('S', 'H'):
                if fork and fork['points']['128']['action'] == 'keep':
                    good = False
                continue
            shared = case['shared']['probes']
            deployed = fork['deployed']['probes'] if fork else shared
            qualified = (old_cost(case, deployed) <= LIMIT and
                         deployed['H'] - shared['H'] <= LIMIT)
            good &= qualified
            if policy == 'p0':
                returned = fork['final']['return']
                useful = returned['without_parent'] - returned['all'] > LIMIT
                detected = any(p['action'] == 'keep' for p in fork['points'].values())
                repeat |= (old_cost(case, shared) > LIMIT and qualified) or (useful and detected)
        if good:
            passed.append(policy)
    print(order, 'policies meeting all deployment criteria', passed)
    return repeat


def verify(base, out):
    raw = (base / 'summary.json').read_bytes()
    source = json.loads(raw)
    record = json.loads((out / 'summary.json').read_text())
    require(record['base'] == sha256(raw).hexdigest() and record['seed'] == source['seed'] == 2701
            and record['draw'] == 2915, 'Starting archive or seeds')
    require(record['data']['order'] ==
            'ed8f5fd8507d14426ef88ceefd5c883674893dcc027d728758f8cf080fc24f41', 'F87 order')
    require(record['first_return']['selected'] ==
            'cd31166add8e9c2bac6e2d6c120ede2d8127cc6aad79e93ba3f6d3942e8639b7'
            and record['first_return']['order'] ==
            '4a17dae4bc14278166fcb737643857288b11043365a7fa60692d068eda466a18', 'F89 order')
    orders = record['orders']
    require(set(orders) in ({'SG'}, {'SG', 'GS'}), 'Unexpected training orders')
    # The open F87 summary pins the exact 512 rows, including each context letter.
    rows_seen = {
        'H': '3c6a00b2bdf84efb73412d4e9619c6ee5a8668780d1c76720cd0422cbac729f7',
        'ae': 'd02f0daa29042937b18dd2c8cdb7fdadbb650f3f4c53156c16a408325235b69e',
        'io': '5edda52ecd0d8cbeb77007ee7f563ad9d7bc80beb83f8b10d44302588425c803',
    }
    count = 0
    for order, cases in orders.items():
        require(set(cases) == {'H', 'ae', 'io', 'S'}, f'{order} missing stream')
        winner = source['arms'][order]['winner']
        history, end, earlier, earlier_steps = check_history(base, out, order, winner)
        require(cases['S']['origin']['steps'] == earlier_steps, 'Earlier S optimizer counts')
        origin = cases['H']['origin']
        require(origin['models'] == winner['hashes']['8192']
                and origin['steps'] == winner['steps']['8192'], 'F64 starting state')
        require(cases['ae']['origin'] == cases['io']['origin'] == origin, 'Different starts')
        for case, item in cases.items():
            prefix, start = (history[:-1024], earlier) if case == 'S' else (history, end)
            count += check_case(out, order, case, item, prefix, start,
                                winner['probes']['8192'], rows_seen)
        repeat = outcomes(order, cases)
        if order == 'SG':
            require(record['confirm'] == repeat == ('GS' in orders), 'Reversal trigger')
    print(f'Checked {4 * len(orders)} streams, {count} forks, {count * len(TIMES)} early decisions, '
          'ablations, probes, deployment and first-return forecasts.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    verify(args.base, args.out)
