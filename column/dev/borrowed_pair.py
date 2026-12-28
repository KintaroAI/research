"""C99. Request one additional frozen sender after the first contradiction on every route."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import process_time

import numpy as np

import crossed_pairs as c91
from crossed_pairs import old


C91 = 'd6fb1b76410f64c725af18b7ab051f7624bea75d5ac7ee3f7cb428c84d2b212c'
C94 = '5261bcd6375a1f7069f4b364228859d9bc342e338f9e8757b0b0a1e49717772a'
ARMS = ('Base', 'Borrow', 'Blind', 'Echo', 'Across', 'Early')
ORDERS = ('Increasing', 'Shuffled')
WEIGHT = 60
FIELDS = ('live', 'request', 'after', 'live_new', 'choice', 'answer', 'missing', 'flipped',
          'old_loss', 'left_loss', 'right_loss')


def menu(layout, i, start):
    """Read public sender addresses and other readers' subscriptions. No task values."""
    pairs = start['paths'][0]['pairs']
    if pairs != start['paths'][1]['pairs']:
        return []
    options = {}
    for name in ('Demand', 'Shuffled'):
        net = layout['stats'][name]['net']
        for j, pair in enumerate(net['senders']):
            others = [r for r, slots in enumerate(net['routes']) if r != i and j in slots]
            if others and set(pair).issubset(start['support']):
                options.setdefault(tuple(pair), dict(arm=name, index=j, pair=pair,
                    subscribers=others, cross=pair not in pairs))
    return [options[p] for p in sorted(options)]


def combine(upper, local, c):
    """Only the ordinary two-bit key and a borrowed message reach this circuit."""
    a, b = divmod(local, 2)
    d = int(upper[2*a+c])
    e = int(upper[2*b+c])
    f = int(upper[2*d+b])
    return 2*c+f, 2*d+e


def supply(layout, start, item):
    """Cache all 16 possible outputs. Practice delivers only requested rows."""
    net = layout['stats'][item['arm']]['net']
    sender = net['rules'][item['index']]['table']
    demand = start['paths'][0]
    x, y = (start['support'].index(j) for j in item['pair'])
    bits = [int(sender[2*r[x]+r[y]]) for r in product((0, 1), repeat=4)]
    replies = [[combine(demand['table'], code, c ^ flip)
                for code, c in zip(demand['keys'], bits, strict=True)] for flip in range(2)]
    return dict(**item, table=sender, bits=bits, new=list(map(list, zip(*replies[0], strict=True))),
                swap=list(map(list, zip(*replies[1], strict=True))))


def inspect_messages(start, item):
    """After training, recover which pair parity each message carries, up to sign."""
    assert all(a ^ b == 3 for x, y in zip(item['new'], item['swap'], strict=True)
               for a, b in zip(x, y, strict=True))
    if not item['cross']:
        return []
    result = []
    rows = tuple(product((0, 1), repeat=4))
    for route in item['new']:
        signals = []
        for bit in (1, 0):
            replies = [(v >> bit) & 1 for v in route]
            pair, = [[start['support'][x], start['support'][y]] for part in old.SPLITS for x, y in part
                     if [r[x] ^ r[y] ^ replies[0] for r in rows] == replies]
            signals.append(dict(pair=pair, sign=replies[0]))
        assert sorted(signals[0]['pair']+signals[1]['pair']) == start['support']
        result.append(signals)
    assert len({tuple(m['pair']) for ms in result for m in ms} |
               set(map(tuple, start['paths'][0]['pairs']))) == 6
    return result


def options(nbr):
    """Raw continuation 0 is Base, 1 is Early, 2 onward request a specific address."""
    if not nbr:
        return {arm: [0] for arm in ARMS}
    crossing = [i for i, item in enumerate(nbr, 2) if item['cross']]
    echo = [i for i, item in enumerate(nbr, 2) if not item['cross']]
    assert len(echo) == 2 and 1 <= len(crossing) <= 3
    return dict(Base=[0], Borrow=crossing[:1], Blind=list(range(2, 2+len(nbr))),
                Echo=echo, Across=crossing, Early=[1])


@lru_cache
def practice(k, order):
    rows, seen = old.subsets(k)
    if order == 'Increasing':
        return rows, seen
    assert order == 'Shuffled'
    out = [sorted(row, key=lambda j: sha256(f'C99/{k}/{m}/{j}'.encode()).digest())
           for row, m in zip(rows, seen, strict=True)]
    return np.array(out, dtype=np.uint16), seen


class Bank:
    """Parallel independent episodes. Store visit counts for diagnostics only."""
    def __init__(self, n, width):
        self.votes = np.zeros((n, width, 4), dtype=np.int8)
        self.visits = np.zeros_like(self.votes)
        self.cost = np.zeros((n, width), dtype=np.int8)
        self.axes = np.arange(width)
        self.live = np.zeros(n, dtype=np.uint16)
        self.after = np.zeros_like(self.live)
        self.live_new = np.zeros_like(self.live)

    def best(self):
        which = self.cost.argmin(axis=1)
        return which, self.cost[np.arange(len(which)), which]

    def guess(self, batch, keys, route, fallback):
        val = self.votes[batch, route, keys[np.arange(len(batch)), route]]
        return (val > 0) | ((val == 0) & fallback)

    def update(self, batch, keys, answer):
        step = 2*answer.astype(np.int8)-1
        index = (batch[:, None], self.axes, keys)
        val = self.votes[index]
        self.cost[batch] += (val*step[:, None] < 0)
        self.votes[index] = val+step[:, None]
        self.visits[index] += 1

    def frozen(self, batch, keys, route, fallback):
        cols = keys[route]
        index = (batch[:, None], route[:, None], cols)
        v = self.votes[index]
        return (packed((v > 0) | ((v == 0) & fallback[:, None])),
                packed(self.visits[index] == 0))


def packed(bits):
    return (bits*old.BIT).sum(axis=1, dtype=np.uint16)


def feedback(guess, target):
    assert guess.dtype == bool and guess.shape == target.shape
    correct = guess == target
    answer = guess ^ ~correct
    assert np.array_equal(answer, target)
    return answer


def learn(rows, codes, variants, truth):
    """Each entry in variants is an isolated counterfactual with a single donor.
    The shared Base uses only its own observations. The new banks see no history.
    """
    n, k = rows.shape
    batch = np.arange(n)
    base = Bank(n, len(codes))
    total = np.zeros(n, dtype=np.int8)
    never = np.full(n, k+1, dtype=np.uint16)
    first = never.copy()
    zero = np.zeros(n, dtype=np.uint16)
    active = [(Bank(n, 2), keys, swap, zero if early else first) for early, keys, swap in variants]
    for t, row in enumerate(rows.T, 1):
        mark = old.BIT[row]
        default = total > 0
        current = codes[:, row].T
        which, threshold = base.best()
        prior = base.guess(batch, current, which, default)
        base.live |= prior*mark
        # Gate before obtaining any new inputs or answers for the current event.
        for bank, keys, _, when in active:
            ready = np.flatnonzero(when < t)
            offered = keys[:, row[ready]].T
            choice, loss = bank.best()
            choose = (when+1 < t) & (loss < threshold)
            answer = prior.copy()
            take = ready[choose[ready]]
            answer[take] = bank.guess(take, offered[choose[ready]], choice[take], default[take])
            bank.live |= answer*mark
            bank.live_new |= choose*mark
            bank.after[ready] |= mark[ready]
            report = feedback(answer, truth[row])
            bank.update(ready, offered, report[ready])
        report = feedback(prior, truth[row])
        base.update(batch, current, report)
        total += 2*report.astype(np.int8)-1
        first[(first > t) & (base.cost.min(axis=1) > 0)] = t

    pick, loss = base.best()
    prediction, unknown = base.frozen(batch, codes, pick, total > 0)
    if not active:
        assert (first == k+1).all()
    trajectories = [[base.live, never, zero, zero, pick, prediction, unknown, prediction, loss, zero, zero]]
    for bank, keys, swap, when in active:
        choice, amount = bank.best()
        use = (when < k) & (amount < loss)
        take = batch[use]
        assert np.all(bank.visits.sum(axis=2) == np.bitwise_count(bank.after)[:, None])
        route = choice[take]
        pred, miss, changed = prediction.copy(), unknown.copy(), prediction.copy()
        pred[take], miss[take] = bank.frozen(take, keys, route, total[take] > 0)
        changed[take] = bank.frozen(take, swap, route, total[take] > 0)[0]
        trajectories.append([bank.live, when, bank.after, bank.live_new, np.where(use, choice+3, pick),
                              pred, miss, changed, loss, *bank.cost.T])
    return np.asarray(trajectories, dtype='<u2')


def variants(nbr):
    if not nbr:
        return []
    primary = next(q for q in nbr if q['cross'])
    return [(i == 0, np.array(item['new'], dtype=np.int8), np.array(item['swap'], dtype=np.int8))
            for i, item in enumerate([primary, *nbr])]


def count(mask):
    return int(mask.sum())


def measure(trace, primary, k, rows, seen, truth, composed):
    n = len(seen)
    held = ~seen
    target = np.uint16(old.BIT[truth > 0].sum())
    rare = target if target.bit_count() == 4 else ~target
    errors = np.bitwise_count((trace[:, 5] ^ target) & held)
    all_counts = []
    for j, (live, when, after, active, pick, final, missing, flipped, *_) in enumerate(trace):
        extra = pick >= 3
        change = final ^ trace[0, 5]
        spent = count(np.bitwise_count(after))
        never = when > k
        diff = final ^ target
        seen_fresh = held & ~missing
        unseen = missing & held
        counts = dict(held=count(errors[j]), live=count(np.bitwise_count((live ^ target) & seen)),
            rare=count(np.bitwise_count(diff & held & rare)), exact=count(final == target),
            request=count(~never), spent=spent, used=count(extra), active=count(np.bitwise_count(active)),
            new_held=count(errors[j, extra]), unseen=count(np.bitwise_count(unseen[extra])),
            unseen_errors=count(np.bitwise_count((diff & unseen)[extra])),
            seen_errors=count(np.bitwise_count((diff & seen_fresh)[extra])),
            held_changes=count(np.bitwise_count(change & held)),
            live_changes=count(np.bitwise_count(live ^ trace[0, 0])),
            helped=count(errors[j] < errors[0]), hurt=count(errors[j] > errors[0]),
            flip_changes=count(np.bitwise_count((flipped ^ final) & held)),
            flip_held=count(np.bitwise_count((flipped ^ target) & held)),
            practice_calls=(9 if composed else 6)*n*k+6*spent,
            messages=(10 if composed else 4)*n*k+10*spent,
            test_calls=(n+count(pick >= 2))*3*(16-k))
        assert counts['seen_errors']+counts['unseen_errors'] == counts['new_held']
        all_counts.append(counts)
    times = {}
    cases = {}
    if len(trace) > 1:
        when, pick = trace[primary, 1], trace[primary, 4]
        lag = k-when.astype(int)
        for delay in np.unique(lag):
            idx = lag == delay
            key = str(delay) if delay >= 0 else 'none'
            times[key] = dict(episodes=count(idx), base=count(errors[0, idx]),
                borrow=count(errors[primary, idx]), early=count(errors[1, idx]), used=count((pick >= 3) & idx))
        for name, selected in [('help', errors[primary] < errors[0]), ('hurt', errors[primary] > errors[0]),
                  ('unused', lag == 0), ('silent', lag < 0),
                  ('new', (pick >= 3) & ((trace[primary, 6] & held) != 0))]:
            if selected.any():
                i = int(selected.argmax())
                cases[name] = dict(rows=rows[i].tolist(), outcomes=trace[:, :, i].tolist())
    return dict(counts=all_counts, times=times, examples=cases, sha256=sha256(trace.tobytes()).hexdigest())


def run_reader(job):
    seed, i, layout = job
    before = old.digest(layout)
    start = old.retained(layout, i)
    circuit = c91.connect(start['paths'])
    codes = c91.messages(start, circuit)[:3]
    nbr = [supply(layout, start, item) for item in menu(layout, i, start)]
    assert bool(nbr) != bool(circuit)
    primary = options(nbr)['Borrow'][0]
    alternatives = variants(nbr)
    tasks, cpu = [], Counter()
    for split, rule in product(range(3), old.RULES):
        y = old.goal(split, rule)
        records = {}
        for k in (8, 12):
            scores = {}
            for order in ORDERS:
                rows, mask = practice(k, order)
                time = process_time()
                states = learn(rows, codes, alternatives, y)
                cpu['training'] += process_time()-time
                time = process_time()
                scores[order] = measure(states, primary, k, rows, mask, y, bool(circuit))
                cpu['scoring'] += process_time()-time
            records[str(k)] = scores
        tasks.append(dict(split=split, rule=rule, group=old.group(start, split), target=''.join(map(str, y)),
                          scores=records))
    if circuit:
        circuit.update(c91.meanings(start, circuit))
    for item in nbr:
        item['signals'] = inspect_messages(start, item)
    assert old.digest(layout) == before and start == old.retained(layout, i)
    return seed, dict(reader=i, start=start, circuit=circuit, neighbors=nbr, tasks=tasks), cpu


def compare(record, previous):
    assert all(record[x] == previous[x] for x in ('reader', 'start', 'circuit'))
    for current, prev in zip(record['tasks'], previous['tasks'], strict=True):
        assert all(current[x] == prev[x] for x in ('rule', 'split', 'group', 'target'))
        for k in ('8', '12'):
            for order, score in current['scores'][k].items():
                ref = prev['scores'][k]['counts']
                for name in ('held', 'exact', 'rare', 'live'):
                    if order == 'Increasing' or name != 'live':
                        assert score['counts'][0][name] == ref['Cross_'+name]
                for row in score['counts'][2:]:
                    if current['group'] != 'NeitherSame':
                        assert row['request'] == 0 and row['live_changes'] == 0 and row['held_changes'] == 0


def summarize(evidence, k, order):
    groups, delays = defaultdict(Counter), defaultdict(Counter)
    for seed, batch in evidence.items():
        for reader in batch:
            indices = options(reader['neighbors'])
            for task in reader['tasks']:
                g = task['group']
                missing = g == 'NeitherSame'
                labels = ('All', seed, g, 'Unavailable' if missing else 'Representable')
                score = task['scores'][str(k)][order]
                n = len(old.subsets(k)[0])
                one = Counter(tasks=1, episodes=n, held=n*(16-k), shown=k*n, rare=n*(16-k)//4)
                for arm, which in indices.items():
                    assert WEIGHT % len(which) == 0
                    for j in which:
                        one.update({arm+'_'+x: v*(WEIGHT//len(which)) for x, v in score['counts'][j].items()})
                for label in labels:
                    groups[label].update(one)
                if missing:
                    for key, counts in score['times'].items():
                        delays[key].update(counts)
    return dict(groups=groups, delays=delays)


def decisions(scores):
    verdicts = {}
    for name, info in scores['8'].items():
        groups = info['groups']
        m, a, r = (groups[key] for key in ('Unavailable', 'All', 'Representable'))
        def wins(z):
            return z['Borrow_held'] < min(z[arm+'_held'] for arm in ('Base', 'Blind', 'Echo'))
        no_loss = all(groups[u]['Borrow_held'] <= groups[u]['Base_held'] for u in old.SEEDS)
        same = r['Borrow_live_changes'] == r['Borrow_held_changes'] == r['Borrow_request'] == 0
        verdicts[name] = dict(gain=wins(m) and wins(a) and no_loss and same,
            causal=m['Borrow_held'] < m['Borrow_flip_held'],
            efficiency=a['Borrow_practice_calls'] < a['Early_practice_calls']
            and all(z['Borrow_held'] <= z['Early_held'] for z in (a, m)))
    return {test: all(verdicts[o][test] for o in ORDERS) for test in verdicts[ORDERS[0]]}


def read(path, expected):
    blob = path.read_bytes()
    assert sha256(blob).hexdigest() == expected
    return json.loads(blob)


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'prior', 'ask', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    layouts = read(args.base/'summary.json', old.C86)['layouts']
    jobs = [(seed, i, layouts[seed]) for seed in old.SEEDS for i in range(8)]
    evidence, cpu = defaultdict(list), defaultdict(Counter)
    with ProcessPoolExecutor(args.jobs) as pool:
        for seed, reader, times in pool.map(run_reader, jobs):
            evidence[seed].append(reader)
            cpu[seed].update(times)
            print(seed, reader['reader']+1, 'of 8 readers complete', flush=True)
    for seed, records in read(args.prior/'evidence.json', C91).items():
        for current, previous in zip(evidence[seed], records, strict=True):
            compare(current, previous)
    scores = {str(k): {s: summarize(evidence, k, s) for s in ORDERS} for k in (8, 12)}
    prior = read(args.ask/'summary.json', C94)['groups']
    context = {}
    for key in ('All', 'Unavailable', 'Representable'):
        r = prior[key]
        z = scores['8']['Increasing']['groups'][key]
        assert 35*z['Base_held']*12 == r['Priority_None_held']*WEIGHT
        assert z['held']*35 == r['held']
        context[key] = {x: r['Priority_'+x+'_held']//12 for x in ('None', 'Uniform', 'Split')}
        assert all(12*y == r['Priority_'+x+'_held'] for x, y in context[key].items())
        context[key]['held'] = r['held']
    results = decisions(scores)
    summary = old.encode(dict(scores=scores, context=context, decision=results, fields=FIELDS,
                              weight=WEIGHT, arms=ARMS))
    detail = old.encode(evidence)
    html = Path(__file__).with_suffix('.html.in').read_text()
    viewer = html.replace('@SUMMARY@', summary).replace('@EVIDENCE@', detail)
    args.out.mkdir(parents=True)
    hashes = []
    for name, data in {'summary.json': summary, 'evidence.json': detail, 'resources.json': old.encode(cpu),
                       'comparison.html': viewer}.items():
        blob = (data+'\n').encode()
        (args.out/name).write_bytes(blob)
        hashes.append(f'{sha256(blob).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(hashes))
    print('C91 and C94 restored. Decisions', results)


if __name__ == '__main__':
    main()
