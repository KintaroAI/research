"""C94 self-review. Enumerate every four-entry function and score all candidate branches."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

import check_crossed_pairs as c91
from check_crossed_pairs import ALL, SIZE, count, mask, prior


C91 = 'd6fb1b76410f64c725af18b7ab051f7624bea75d5ac7ee3f7cb428c84d2b212c'
MODES = ['Priority', 'Vote', 'Reverse']
POLICIES = ['None', 'First', 'Last', 'Uniform', 'Split', 'SplitFirst', 'SplitLast', 'Leaders']
BITS = np.array([2**k for k in range(16)], dtype='<u2')
TRAIN = np.array(list(combinations(range(16), 8)))
OPTIONS = np.array(list(combinations(range(8), 4)))
# In the middle layer of the subset lattice, complements come in reverse order.
OTHER = TRAIN[::-1]
SEEN = BITS[TRAIN].sum(axis=1, dtype=np.uint16)
assert np.all(SEEN[::-1] == 65535-SEEN)


def hypotheses(routes, target):
    """Keep duplicate functions when separate routes can realize them."""
    functions = []
    for route in routes:
        for template in product((False, True), repeat=4):
            functions.append(sum(m for m, one in zip(route, template, strict=True) if one))
    responses = np.array(functions, dtype=np.uint16)
    mistakes = SIZE[(responses[:, None] ^ target) & ALL]
    survivors = mistakes == mistakes.min(axis=0)
    size = survivors.sum(axis=0, dtype=np.uint8)
    positive = (responses[:, None] & BITS) != 0
    votes = survivors.T.astype(np.uint8) @ positive.astype(np.uint8)
    fallback = SIZE[ALL & target] > SIZE[ALL & (65535-target)]
    one = (2*votes > size[:, None]) | ((2*votes == size[:, None]) & fallback[:, None])
    voted = (one*BITS).sum(axis=1, dtype=np.uint16)

    rows, losses = map(np.stack, zip(*(prior.solve(route, target) for route in routes), strict=True))
    cheapest = losses == losses.min(axis=0)
    first = rows[losses.argmin(axis=0), ALL]
    reverse = rows[::-1][losses[::-1].argmin(axis=0), ALL]
    active = np.where(cheapest[:, :, None], rows[:, :, None] & BITS, 0)
    support = (active != 0).sum(axis=0, dtype=np.uint8)
    dissent = np.minimum(support, cheapest.sum(axis=0, dtype=np.uint8)[:, None]-support)
    return np.stack([first, voted, reverse], axis=1), losses.T, size, votes, dissent


def best(scores):
    top = scores[:, OPTIONS]
    return ((top == top.max(axis=2, keepdims=True))*BITS[:4]).sum(axis=2, dtype=np.uint8)


def replay(routes, target):
    forecasts, loss, count_all, votes, diss = hypotheses(routes, target)
    mask8 = np.zeros(len(TRAIN), dtype=np.uint16)
    live = np.zeros((len(TRAIN), 3), dtype=np.uint16)
    for raw in TRAIN.T:
        live = live*2 + ((forecasts[mask8] & BITS[raw, None]) > 0)
        mask8 += BITS[raw]
    assert np.array_equal(mask8, SEEN)
    mass = count_all[SEEN]
    yes, dissent = votes[SEEN[:, None], OTHER], diss[SEEN[:, None], OTHER]
    states = dict(live=live, conflicts=loss[SEEN], mass=mass, yes=yes, leaders=dissent,
        split=best(np.minimum(yes, mass[:, None]-yes)), simple=best(dissent),
        before=forecasts[SEEN], after=forecasts[SEEN[:, None] | BITS[OTHER]])
    return states


def weights():
    """Integrate all earliest ties by counting the 24 orders explicitly."""
    from itertools import permutations
    out = np.zeros((16, 4), dtype=np.uint8)
    for subset in range(1, 16):
        for order in permutations(range(4)):
            winner = next(i for i in order if subset & (2**i))
            out[subset, winner] += 1
    assert not (out % 2).any()
    return out//2


WEIGHT = weights()


def audit(data, target, selected, examples):
    table = {name: value[selected] for name, value in data.items()}
    seen, rest = SEEN[selected], OTHER[selected]
    n = len(seen)
    a, b = table['split'], table['simple']
    totals = dict(patterns=n, pools=a.size, held=a.size*4,
        no_fit=count((table['conflicts'] > 0).all(axis=1)), mass=count(table['mass']),
        single=count(table['mass'] == 1), all_tied=count(SIZE[a] == 4),
        leader_tied=count(SIZE[b] == 4), unique=count(SIZE[a] == 1),
        hidden=count((SIZE[a] < 4) & (SIZE[b] == 4)))
    pictures = {}
    on_test = BITS[rest[:, OPTIONS[::-1]]].sum(axis=2, dtype=np.uint16)
    beginnings = np.array([next(j for j in range(4) if m & (2**j)) for m in range(1, 16)])
    endings = np.array([int(m).bit_length()-1 for m in range(1, 16)])
    stage_labels = (((BITS[TRAIN[selected]] & target) != 0)*BITS[7::-1]).sum(axis=1, dtype=np.uint16)
    for m, mode in enumerate(MODES):
        endpoint = table['before'][:, m]
        changed = table['after'][:, :, m]
        rest_errors = endpoint ^ target
        empty = SIZE[on_test & rest_errors[:, None]]
        raw = SIZE[(changed[:, OPTIONS] ^ target) & on_test[:, :, None]]
        exact = changed[:, OPTIONS] == target
        query = (BITS[rest[:, OPTIONS]] & rest_errors[:, None, None]) != 0
        totals[mode+'_None_held'] = count(empty)*12
        totals[mode+'_None_exact'] = count(endpoint == target)*70*12
        totals[mode+'_live'] = count(SIZE[table['live'][:, m] ^ stage_labels])

        def calculate(values):
            # Accumulate each selected position separately, using the direct row masks.
            earliest, latest = beginnings[a-1], endings[a-1]
            return {'First': values[:, :, 0]*12, 'Last': values[:, :, -1]*12,
                'Uniform': values.sum(axis=2, dtype=np.uint8)*3,
                'Split': (WEIGHT[a]*values).sum(axis=2, dtype=np.uint8),
                'Leaders': (WEIGHT[b]*values).sum(axis=2, dtype=np.uint8),
                'SplitFirst': np.take_along_axis(values, earliest[:, :, None], 2)[:, :, 0]*12,
                'SplitLast': np.take_along_axis(values, latest[:, :, None], 2)[:, :, 0]*12}

        results = calculate(raw)
        for name, scores in (('held', results), ('exact', calculate(exact)), ('ask', calculate(query))):
            for policy, values in scores.items():
                totals[f'{mode}_{policy}_{name}'] = count(values)
        for name, control in [('Uniform', results['Uniform']), ('None', empty*12)]:
            totals[mode+'_better_'+name] = count(results['Split'] < control)
            totals[mode+'_worse_'+name] = count(results['Split'] > control)
        if examples and m < 2:
            for key, match in [('help', results['Split'] < results['Uniform']),
                               ('hurt', results['Split'] > results['Uniform']),
                               ('loss', results['Split'] > empty*12)]:
                if match.any():
                    pictures[mode+'_'+key] = divmod(int(match.argmax()), len(OPTIONS))
    if not examples:
        return totals
    examples_out = {}
    for key, (i, p) in (pictures or {'tie': (0, 0)}).items():
        pool = OPTIONS[p]
        examples_out[key] = dict(seen=int(seen[i]), pool=int(65535-seen[i]-on_test[i, p]),
                count=int(table['mass'][i]), yes=table['yes'][i, pool].tolist(),
                leaders=table['leaders'][i, pool].tolist(), conflicts=table['conflicts'][i].tolist(),
                before=table['before'][i].tolist(), after=table['after'][i, pool].tolist(),
                live=table['live'][i].tolist())
    binary = b''.join(data[k].astype('<u2').tobytes() for k in sorted(data))
    return dict(counts=totals, examples=examples_out, sha256=sha256(binary).hexdigest())


def reconstruct(job):
    routes, target, evaluate_ties = job
    states = replay(routes, target)
    result = audit(states, target, slice(None), True)
    if evaluate_ties:
        result['blocked'] = audit(states, target, (states['conflicts'][:, :2] == 0).any(axis=1), False)
    return result


def inspect(old_results, base, evidence, workers):
    jobs = defaultdict(list)
    assert set(evidence) == set(prior.SEEDS)
    for seed, readers in evidence.items():
        assert len(readers) == 8
        for i, (reader, saved) in enumerate(zip(readers, old_results[seed], strict=True)):
            assert reader['reader'] == i
            for key in ('reader', 'circuit', 'start'):
                assert reader[key] == saved[key]
            routes, parts = prior.verify_start(base[seed], i, reader['start'])
            x = c91.circuit(reader['start'], parts)
            assert x == reader['circuit']
            # A permutation of the four messages' joint states just permutes the
            # 16 possible tables. Reuse proof work for identical partitions.
            buckets = list(routes[:2])
            if x:
                buckets.append(tuple(sorted(c91.fixed_keys(x['cross']))))
            assert len(reader['tasks']) == 24
            for task, before in zip(reader['tasks'], saved['tasks'], strict=True):
                for name in ('target', 'split', 'rule', 'group'):
                    assert task[name] == before[name]
                assert task['target'] == prior.target_masks(task['split'], task['rule'])
                truth = mask(task['target'])
                representable = any(all((z & truth) in (0, z) for z in group) for group in buckets)
                assert representable == (task['group'] != 'NeitherSame')
                job = (tuple(buckets), truth, task['group'] == 'NeitherDifferent')
                jobs[job].append(task)
                q, earlier = task['counts'], before['scores']['8']['counts']
                assert q['Priority_live'] == earlier['Cross_live']
                assert q['Priority_None_held'] == earlier['Cross_held']*420
                assert q['Priority_None_exact'] == earlier['Cross_exact']*840
                if job[-1]:
                    assert task['blocked']['patterns'] == earlier['old_clean']
                    assert task['blocked']['Priority_None_held'] == earlier['clean_errors']*420
    checked = 0
    with ProcessPoolExecutor(workers) as pool:
        for index, (job, expected) in enumerate(zip(jobs, pool.map(reconstruct, jobs), strict=True), 1):
            for entry in jobs[job]:
                assert {k: v for k, v in entry.items() if k not in ('target', 'split', 'rule', 'group')} == expected
                checked += 1
            if index % 24 == 0:
                print(index, 'of', len(jobs), 'partition and target combinations verified', flush=True)
    assert checked == 1152
    print(checked, 'tasks restored with', len(jobs), 'distinct ordered partition and target combinations')


def validate(summary, evidence):
    assert summary['weight'] == 12 and summary['policies'] == POLICIES and summary['readouts'] == MODES
    names = ('All', 'Representable', 'Unavailable', 'Demand', 'Shuffled', 'Both',
             'NeitherDifferent', 'NeitherSame', 'Blocked')
    assert set(summary['groups']) == set(names) and set(summary['layouts']) == set(prior.SEEDS)
    rows = [(seed, item) for seed, batch in evidence.items() for q in batch for item in q['tasks']]
    for key, stored in {**summary['layouts'], **summary['groups']}.items():
        check = Counter()
        for seed, item in rows:
            group = 'Unavailable' if item['group'] == 'NeitherSame' else 'Representable'
            if key in ('All', seed, group, item['group']):
                check.update(item['counts'])
            if key == 'Blocked':
                check.update(item.get('blocked', {}))
        assert dict(check) == stored
        assert stored['patterns']*70 == stored['pools'] and stored['pools']*4 == stored['held']
    groups = summary['groups']
    main = groups['All']
    assert main['pools'] == 1037836800 and groups['Blocked']['patterns'] == 731640
    expected = {}
    for r in MODES[:2]:
        def loss(q, name):
            return q[r+'_'+name+'_held']
        def wins(q):
            return loss(q, 'Split') < min(loss(q, v) for v in ('None', 'Uniform', 'First'))
        expected[r] = dict(selection=wins(main) and all(loss(q, 'Split') <= loss(q, 'Uniform')
                             for q in summary['layouts'].values()), representable=wins(groups['Representable']),
             unavailable=wins(groups['Unavailable']), completions=all(
                loss(q, 'Split') < loss(q, 'Leaders') for q in (main, groups['Representable'])),
             order=loss(main, 'SplitFirst') < loss(main, 'First') and loss(main, 'SplitLast') < loss(main, 'Last'))
    expected['voting'] = (main['Vote_None_held'] < main['Priority_None_held'] and
                           main['Vote_Split_held'] < main['Priority_Split_held'])
    assert expected == summary['decision']


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'prior', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    source = (args.base/'summary.json').read_bytes()
    earlier = (args.prior/'evidence.json').read_bytes()
    assert sha256(source).hexdigest() == prior.SOURCE and sha256(earlier).hexdigest() == C91
    files = {}
    for line in (args.out/'SHA256SUMS').read_text().splitlines():
        checksum, name = line.split('  ')
        assert name in ('summary.json', 'evidence.json', 'resources.json', 'comparison.html')
        data = (args.out/name).read_bytes()
        assert name not in files and sha256(data).hexdigest() == checksum
        files[name] = data.decode()
    template = Path(__file__).with_name('asking_once.html.in').read_text()
    for field in ('summary', 'evidence'):
        template = template.replace('@'+field.upper()+'@', files[field+'.json'].strip())
    assert files['comparison.html'] == template+'\n'
    summary, evidence, cpu = [json.loads(files[k+'.json']) for k in ('summary', 'evidence', 'resources')]
    assert set(cpu) == set(prior.SEEDS)
    for timing in cpu.values():
        assert set(timing) == {'learning', 'scoring'} and all(v > 0 for v in timing.values())
    inspect(json.loads(earlier), json.loads(source)['layouts'], evidence, args.jobs)
    validate(summary, evidence)
    print('Verified starts, C91 scores, all choices and forecasts, counters, decisions and viewer')


if __name__ == '__main__':
    main()
