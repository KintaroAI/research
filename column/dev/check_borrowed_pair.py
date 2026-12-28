"""C99 self-review. Reconstruct every prediction by intersecting sets of observed patterns."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

import check_crossed_pairs as c91
from check_crossed_pairs import prior, ALL, SIZE, count, mask


BEFORE = 'd6fb1b76410f64c725af18b7ab051f7624bea75d5ac7ee3f7cb428c84d2b212c'
QUESTIONS = '5261bcd6375a1f7069f4b364228859d9bc342e338f9e8757b0b0a1e49717772a'
ORDERS = ['Increasing', 'Shuffled']
METHODS = ['Base', 'Borrow', 'Blind', 'Echo', 'Across', 'Early']
NAMES = ['live', 'request', 'after', 'live_new', 'choice', 'answer', 'missing', 'flipped',
         'old_loss', 'left_loss', 'right_loss']


def available(layout, start, reader):
    """Build a local directory by following other readers' subscriber lists."""
    route, spare = start['paths']
    if route['pairs'] != spare['pairs']:
        return []
    menu = []
    for pair in combinations(start['support'], 2):
        entries = defaultdict(list)
        for arm in ['Demand', 'Shuffled']:
            net = layout['stats'][arm]['net']
            for who, places in enumerate(net['routes']):
                if who != reader:
                    for slot in places:
                        if net['senders'][slot] == list(pair):
                            entries[arm, slot].append(who)
        if not entries:
            continue
        arm, slot = min(entries)
        sender = layout['stats'][arm]['net']['rules'][slot]['table']
        assert sender in ('1001', '0110') and route['table'] in ('1001', '0110')
        a, b = map(set, route['pairs'])
        x = set(pair)
        cross = len(a & x) == len(b & x) == 1
        u = int(route['table'][0])
        left, right = [int(s[0]) for s in route['tables']]
        c = int(sender[0])
        # Express all outputs directly in terms of raw positions and signs.
        parts = ((x, a ^ x ^ b), (a ^ x, b ^ x))
        shifts = ((c, left ^ c ^ right), (u ^ left ^ c, u ^ right ^ c))

        def observations(subset, sign):
            places = [3-start['support'].index(v) for v in subset]
            return [(sum((r >> j) & 1 for j in places)+sign) % 2 for r in range(16)]

        keys, signals = [], []
        for groups, signs in zip(parts, shifts, strict=True):
            h, l = [observations(part, sign) for part, sign in zip(groups, signs, strict=True)]
            keys.append([2*h[i]+l[i] for i in range(16)])
            if cross:
                assert groups[0] | groups[1] == a | b
                assert len(groups[0]) == len(groups[1]) == 2
                signals.append([dict(pair=sorted(part), sign=s) for part, s in zip(groups, signs, strict=True)])
        if cross:
            assert {tuple(sorted(g)) for row in parts for g in row} == {
                tuple(sorted([p, q])) for p in a for q in b}
        menu.append(dict(pair=list(pair), arm=arm, index=slot, subscribers=entries[arm, slot],
            cross=cross, table=sender, bits=observations(x, c), new=keys, signals=signals,
            swap=[[3-k for k in r] for r in keys]))
    return menu


def buckets(codes):
    """Index the ordinary and flipped key categories together, independent of bit labels."""
    masks = c91.fixed_keys(codes)
    return tuple(sorted(zip(masks, masks[::-1], strict=True)))


@lru_cache(maxsize=128)
def functions(routes, truth):
    """Two tie defaults. Evaluate all possible prefix sets by set intersections."""
    all_pred = []
    for route in routes:
        loss, missing, low, high, swapped_low, swapped_high = np.zeros((6, len(ALL)), dtype='<u2')
        for normal, swapped in route:
            one, zero = SIZE[ALL & (normal & truth)], SIZE[ALL & (normal & (65535-truth))]
            loss += np.minimum(one, zero)
            missing[(one+zero) == 0] |= normal
            low[one > zero] |= normal
            high[one >= zero] |= normal
            swapped_low[one > zero] |= swapped
            swapped_high[one >= zero] |= swapped
        all_pred.append([loss, missing, low, high, swapped_low, swapped_high])
    table = np.array(all_pred)
    best = table[:, 0].argmin(axis=0).astype(np.uint16)
    return np.vstack([best, table[best, :, ALL].T])


@lru_cache
def subsets(k, order):
    rows = list(combinations(range(16), k))
    if order == 'Shuffled':
        def permute(values):
            stem = 'C99/%d/%d/' % (k, sum(2**v for v in values))
            return tuple(sorted(values, key=lambda v: sha256((stem+str(v)).encode('ascii')).hexdigest()))
        rows = [permute(v) for v in rows]
    bits = np.array([[2**j for j in r] for r in rows], dtype='<u2').T
    history = np.vstack([np.zeros(bits.shape[1], dtype='<u2'), np.cumsum(bits, axis=0, dtype='<u2')])
    assert (SIZE[history[-1]] == k).all()
    return rows, bits, history


def replay(old, candidates, truth, k, order):
    rows, bits, history = subsets(k, order)
    n = len(rows)
    wider = SIZE[history & truth] > SIZE[history & (65535-truth)]
    b, loss, missing, low, high, _, _ = functions(old, truth)
    baseline = np.where(wider, high[history], low[history])
    negatives = loss[history]
    initial = np.where(negatives[-1] == 0, k+1, np.argmax(negatives > 0, axis=0))
    assert (initial >= 2).all()
    if not candidates:
        assert (initial == k+1).all()
    result = np.zeros((len(candidates)+1, len(NAMES), n), dtype='<u2')
    result[0, 0] = np.bitwise_or.reduce(baseline[:-1] & bits, axis=0)
    result[0, 1] = k+1
    result[0, 4:9] = np.stack([b[history[-1]], baseline[-1], missing[history[-1]], baseline[-1],
                               negatives[-1]])
    for j, fresh in enumerate(candidates, 1):
        opened = initial if j > 1 else np.zeros(n, dtype=int)
        # Strip every pattern through and including the report that authorized the request.
        initial_bits = history[np.minimum(opened, k), np.arange(n)]
        visible = history & (65535-initial_bits)[None, :]
        extra, cost, uncovered, low, high, swap_low, swap_high = functions(fresh, truth)
        take = (visible != 0) & (cost[visible] < negatives)
        final = visible[-1]
        use = take[-1]
        table = np.where(take, np.where(wider, high[visible], low[visible]), baseline)
        swap = np.where(wider[-1], swap_high[final], swap_low[final])
        result[j, 0] = np.bitwise_or.reduce(table[:-1] & bits, axis=0)
        result[j, 1] = opened
        result[j, 2] = final
        result[j, 3] = np.where(take[:-1], bits, 0).sum(axis=0, dtype=np.uint16)
        result[j, 4] = np.where(use, 3+extra[final], result[0, 4])
        result[j, 5] = table[-1]
        result[j, 6] = np.where(use, uncovered[final], result[0, 6])
        result[j, 7] = np.where(use, swap, baseline[-1])
        result[j, 8] = negatives[-1]
        for h, branch in enumerate(fresh):
            parts = tuple(sorted(set(a for a, _ in branch if a)))
            result[j, 9+h] = prior.solve(parts, truth)[1][final]
    return result


def summarize(result, truth, k, order, chosen, earlier):
    rows, _, history = subsets(k, order)
    seen, hidden = history[-1], 65535-history[-1]
    n = len(rows)
    tests = n*(16-k)
    rare = truth if truth.bit_count() == 4 else 65535-truth
    errors = (result[:, 5] ^ truth) & hidden
    tally = SIZE[errors]
    stats = []
    for j, row in enumerate(result):
        new = row[4] > 2
        after = np.maximum(k-row[1].astype(int), 0)
        assert np.array_equal(after, SIZE[row[2]])
        changed = row[5] ^ result[0, 5]
        misses = count(SIZE[errors[j, new] & row[6, new]])
        hits = count(SIZE[errors[j, new]])-misses
        spent = count(after)
        stats.append(dict(held=count(tally[j]), exact=count(row[5] == truth),
            request=count(row[1] <= k), spent=spent, used=count(new), active=count(SIZE[row[3]]),
            live=count(SIZE[(row[0] ^ truth) & seen]), rare=count(SIZE[errors[j] & rare]),
            new_held=hits+misses, unseen=count(SIZE[(hidden & row[6])[new]]),
            unseen_errors=misses, seen_errors=hits, held_changes=count(SIZE[changed & hidden]),
            live_changes=count(SIZE[(row[0] ^ result[0, 0]) & seen]),
            helped=count(tally[j] < tally[0]), hurt=count(tally[j] > tally[0]),
            flip_changes=count(SIZE[(row[7] ^ row[5]) & hidden]),
            flip_held=count(SIZE[(row[7] ^ truth) & hidden]),
            practice_calls=6*(k*n+spent)+(3*k*n if len(result) == 1 else 0),
            messages=4*n*k+10*spent+(6*k*n if len(result) == 1 else 0),
            test_calls=3*tests+3*(16-k)*count(row[4] > 1)))
    for key in ('held', 'exact', 'rare', 'live'):
        if key != 'live' or order == 'Increasing':
            assert stats[0][key] == earlier['Cross_'+key]
    times, examples = {}, {}
    if chosen:
        query, used = result[chosen, 1], result[chosen, 4] > 2
        for event in range(2, k+2):
            stays = query == event
            if stays.any():
                times[str(k-event) if event <= k else 'none'] = dict(episodes=count(stays),
                    base=count(tally[0, stays]), early=count(tally[1, stays]),
                    borrow=count(tally[chosen, stays]), used=count(used & stays))
        for label, test in dict(help=tally[chosen] < tally[0], hurt=tally[chosen] > tally[0],
              unused=query == k, silent=query > k,
              new=used & ((result[chosen, 6] & hidden) > 0)).items():
            if test.any():
                first = int(np.flatnonzero(test)[0])
                examples[label] = dict(rows=list(rows[first]), outcomes=result[:, :, first].tolist())
    return dict(counts=stats, times=times, examples=examples, sha256=sha256(result.tobytes()).hexdigest())


def independent(current, earlier, layout):
    i, start = current['reader'], current['start']
    for key in ('reader', 'circuit', 'start'):
        assert current[key] == earlier[key]
    _, pairs = prior.verify_start(layout, i, start)
    circuit = c91.circuit(start, pairs)
    assert circuit == current['circuit']
    directory = available(layout, start, i)
    assert directory == current['neighbors']
    old = tuple(buckets(p['keys']) for p in start['paths'])
    extra = []
    chosen = 0
    if circuit:
        assert not directory
        old += (buckets(circuit['cross']),)
    else:
        chosen = 2+next(j for j, candidate in enumerate(directory) if candidate['cross'])
        extra = [tuple(buckets(z) for z in item['new']) for item in directory]
        extra.insert(0, extra[chosen-2])
    assert len(current['tasks']) == len(earlier['tasks']) == 24
    for task, reference in zip(current['tasks'], earlier['tasks'], strict=True):
        for key in ('rule', 'target', 'split', 'group'):
            assert task[key] == reference[key]
        assert task['target'] == prior.target_masks(task['split'], task['rule'])
        truth = mask(task['target'])
        available_now = any(all(truth & b in (0, b) for b, _ in route) for route in old)
        assert available_now == (task['group'] != 'NeitherSame')
        if not available_now:
            assert any(all((truth & b) in (0, b) for b, _ in route) for route in extra[0])
        assert set(task['scores']) == {'8', '12'}
        for k, results in task['scores'].items():
            assert set(results) == set(ORDERS)
            for order, score in results.items():
                replayed = replay(old, extra, truth, int(k), order)
                if available_now:
                    for row in replayed[2:]:
                        assert (row[1] > int(k)).all()
                        assert np.array_equal(row, replayed[0])
                checked = summarize(replayed, truth, int(k), order, chosen, reference['scores'][k]['counts'])
                assert checked == score, (i, task['rule'], task['split'], k, order)


def audit_rollup(summary, evidence, questions):
    assert summary['weight'] == 60 and summary['fields'] == NAMES and summary['arms'] == METHODS
    assert set(summary['scores']) == {'8', '12'}
    verdict = dict(gain=True, causal=True, efficiency=True)
    for k, results in summary['scores'].items():
        assert set(results) == set(ORDERS)
        for order, data in results.items():
            counts, times = defaultdict(Counter), defaultdict(Counter)
            n = len(subsets(int(k), order)[0])
            for seed, readers in evidence.items():
                for r in readers:
                    labels = [item['cross'] for item in r['neighbors']]
                    if labels:
                        assert labels.count(False) == 2
                        novel = [j+2 for j, v in enumerate(labels) if v]
                        same = [j+2 for j, v in enumerate(labels) if not v]
                        variants = [[0], [novel[0]], sorted(novel+same), same, novel, [1]]
                    else:
                        variants = [[0]]*6
                    for task in r['tasks']:
                        table = task['scores'][k][order]
                        subtotal = dict(tasks=1, episodes=n, shown=n*int(k), held=n*(16-int(k)), rare=n*(16-int(k))//4)
                        for arm, entries in zip(METHODS, variants, strict=True):
                            records = [table['counts'][j] for j in entries]
                            for metric in records[0]:
                                total = sum(record[metric] for record in records)
                                assert total*60 % len(records) == 0
                                subtotal[arm+'_'+metric] = total*60//len(records)
                        group = task['group']
                        status = 'Unavailable' if group == 'NeitherSame' else 'Representable'
                        for category in ('All', seed, status, group):
                            counts[category].update(subtotal)
                        if status == 'Unavailable':
                            for time, row in table['times'].items():
                                times[time].update(row)
            assert counts == data['groups'] and times == data['delays']
            a, m, good = [counts[key] for key in ('All', 'Unavailable', 'Representable')]
            assert a['tasks'] == 1152 and m['tasks'] == 208
            assert sum(t['episodes'] for t in times.values()) == m['episodes']
            assert sum(t['borrow'] for t in times.values())*60 == m['Borrow_held']
            for key in ('practice_calls', 'messages', 'spent', 'request'):
                assert len({a[name+'_'+key] for name in METHODS[1:-1]}) == 1
            assert good['Borrow_live_changes'] == good['Borrow_held_changes'] == good['Borrow_request'] == 0
            if k == '8':
                assert m['Borrow_request'] == 60*questions['Unavailable']['no_fit']
                for group in ('All', 'Representable', 'Unavailable'):
                    ref, here = questions[group], summary['context'][group]
                    assert here['held'] == ref['held'] == counts[group]['held']*35
                    for name in ('None', 'Uniform', 'Split'):
                        assert here[name]*12 == ref['Priority_'+name+'_held']
                    assert here['None']*60 == counts[group]['Base_held']*35
                if any(counts[seed]['Borrow_held'] > counts[seed]['Base_held'] for seed in prior.SEEDS):
                    verdict['gain'] = False
                for item in (m, a):
                    if any(item[key+'_held'] <= item['Borrow_held'] for key in ('Base', 'Blind', 'Echo')):
                        verdict['gain'] = False
                    if item['Early_held'] < item['Borrow_held']:
                        verdict['efficiency'] = False
                if a['Early_practice_calls'] <= a['Borrow_practice_calls']:
                    verdict['efficiency'] = False
                if m['Borrow_flip_held'] <= m['Borrow_held']:
                    verdict['causal'] = False
    assert verdict == summary['decision']


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    args = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'prior', 'ask', 'out'):
        args.add_argument('--'+name, type=Path, required=True)
    opt = args.parse_args()
    def load(path, checksum):
        b = path.read_bytes()
        assert sha256(b).hexdigest() == checksum
        return json.loads(b)
    source = load(opt.base/'summary.json', prior.SOURCE)['layouts']
    previous = load(opt.prior/'evidence.json', BEFORE)
    questions = load(opt.ask/'summary.json', QUESTIONS)['groups']
    contents = {}
    for line in (opt.out/'SHA256SUMS').read_text().splitlines():
        digest, name = line.split()
        blob = (opt.out/name).read_bytes()
        assert sha256(blob).hexdigest() == digest and name not in contents
        contents[name] = blob.decode()
    assert set(contents) == {'summary.json', 'evidence.json', 'resources.json', 'comparison.html'}
    summary, evidence, times = [json.loads(contents[n+'.json']) for n in ('summary', 'evidence', 'resources')]
    template = Path(__file__).with_name('borrowed_pair.html.in').read_text()
    assert template.replace('@SUMMARY@', contents['summary.json'].rstrip()).replace(
        '@EVIDENCE@', contents['evidence.json'].rstrip())+'\n' == contents['comparison.html']
    assert set(times) == set(evidence) == set(prior.SEEDS)
    assert sum(bool(q['neighbors']) for l in evidence.values() for q in l) == 13
    for seed, batch in evidence.items():
        assert set(times[seed]) == {'training', 'scoring'} and min(times[seed].values()) > 0
        assert len(batch) == 8
        for j, r in enumerate(batch):
            assert r['reader'] == j
            independent(r, previous[seed][j], source[seed])
        print('Restored all circuits, histories and decisions on', seed, flush=True)
    audit_rollup(summary, evidence, questions)
    print('Verified 1152 tasks, both budgets and orders, comparisons, controls, timings and viewer')


if __name__ == '__main__':
    main()
