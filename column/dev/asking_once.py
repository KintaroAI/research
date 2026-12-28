"""C94. Choose a question and evaluate on a disjoint set, averaging all pool orders."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from time import process_time

import numpy as np

import crossed_pairs as c91
from crossed_pairs import old


PRIOR = 'd6fb1b76410f64c725af18b7ab051f7624bea75d5ac7ee3f7cb428c84d2b212c'
READOUTS = ('Priority', 'Vote', 'Reverse')
ASK = ('None', 'First', 'Last', 'Uniform', 'Split', 'SplitFirst', 'SplitLast', 'Leaders')
POOLS = np.array(list(combinations(range(8), 4)), dtype=np.uint8)
POOL_MASK = (1 << POOLS).sum(axis=1).astype(np.uint8)
SIZE = np.bitwise_count(np.arange(256, dtype=np.uint8))
WEIGHTS = np.zeros((16, 4), dtype=np.uint8)
EARLY = np.zeros_like(WEIGHTS)
LATE = np.zeros_like(WEIGHTS)
for code in range(1, 16):
    indices = [j for j in range(4) if code & (1 << j)]
    WEIGHTS[code, indices] = 12//len(indices)
    EARLY[code, indices[0]] = 12
    LATE[code, indices[-1]] = 12


class Learner:
    """Independent histories per batch row. Counts are shared by equivalent predictors."""
    def __init__(self, n, r):
        self.n = n
        self.margin = np.zeros((n, r, 4), dtype=np.int8)
        self.conflict = np.zeros((n, r), dtype=np.int8)
        self.total = np.zeros(n, dtype=np.int8)
        self.batch, self.route = np.arange(n)[:, None], np.arange(r)

    def update(self, keys, truth):
        step = truth.astype(np.int8)*2-1
        previous = self.margin[self.batch, self.route, keys]
        self.conflict += (previous*step[:, None] < 0)
        self.margin[self.batch, self.route, keys] = previous+step[:, None]
        self.total += step

    def panel(self):
        return Panel(self)


class Panel:
    def __init__(self, state):
        self.state = state
        self.fallback = state.total > 0
        self.keep = state.conflict == state.conflict.min(axis=1)[:, None]
        self.first = self.keep.argmax(axis=1)
        self.last = self.keep.shape[1]-1-self.keep[:, ::-1].argmax(axis=1)
        # Each tied entry doubles the number of optimal tables on a surviving route.
        free = (state.margin == 0).sum(axis=2, dtype=np.uint8)
        self.mass = self.keep.astype(np.uint8) << free
        self.count = self.mass.sum(axis=1, dtype=np.uint8)

    def predict(self, keys):
        s = self.state
        margin = s.margin[s.batch, s.route, keys]
        best = (margin > 0) | ((margin == 0) & self.fallback[:, None])
        leader = (best & self.keep).sum(axis=1, dtype=np.uint8)
        dissent = np.minimum(leader, self.keep.sum(axis=1, dtype=np.uint8)-leader)
        # Exactly half of the completions vote one at a free entry.
        ones = ((margin > 0)*self.mass+(margin == 0)*(self.mass//2)).sum(axis=1, dtype=np.uint8)
        vote = (2*ones > self.count) | ((2*ones == self.count) & self.fallback)
        b = s.batch[:, 0]
        answers = np.stack([best[b, self.first], vote, best[b, self.last]], axis=1)
        return answers, ones, dissent

    def frozen(self, codes):
        """All rows are scored only after the choice. No labels here."""
        s = self.state
        m = np.stack([s.margin[:, j, keys] for j, keys in enumerate(codes)], axis=1)
        best = (m > 0) | ((m == 0) & self.fallback[:, None, None])
        weights = self.mass[:, :, None]
        yes = ((m > 0)*weights+(m == 0)*(weights//2)).sum(axis=1, dtype=np.uint8)
        size = self.count[:, None]
        voted = (yes*2 > size) | ((yes*2 == size) & self.fallback[:, None])
        b = s.batch[:, 0]
        guesses = np.stack([best[b, self.first], voted, best[b, self.last]], axis=1)
        return (guesses*old.BIT).sum(axis=2, dtype=np.uint16)


def report(guesses, labels):
    """Each submitted answer and its own correctness bit yield the same update."""
    assert guesses.dtype == bool and guesses.shape == (len(labels), 3)
    correct = guesses == labels[:, None]
    recovered = guesses ^ ~correct
    assert np.all(recovered == recovered[:, :1])
    return recovered[:, 0]


def ranks(scores):
    """Each choice sees exactly four local scores. Bits specify all maximizers."""
    offered = scores[:, POOLS]
    tied = offered == offered.max(axis=2, keepdims=True)
    return (tied*np.array([1, 2, 4, 8], dtype=np.uint8)).sum(axis=2, dtype=np.uint8)


def episodes(rows, other, codes, y):
    """Eight observations. Fix all choices, then branch once per possible requested row."""
    n = len(rows)
    learner = Learner(n, len(codes))
    live = np.zeros((n, 3), dtype=np.uint16)
    for step in rows.T:
        keys = codes[:, step].T
        guesses = learner.panel().predict(keys)[0]
        live = (live << 1) | guesses
        learner.update(keys, report(guesses, y[step]))
    panel = learner.panel()
    # A given remaining pattern occurs in 35 different question pools. Cache its
    # row-local forecast. Other rows cannot affect it before ranking in a pool.
    predicted, yes, leaders = [np.stack(items, axis=1) for items in zip(*(
        panel.predict(codes[:, step].T) for step in other.T), strict=True)]
    split = ranks(np.minimum(yes, panel.count[:, None]-yes))
    simple = ranks(leaders)
    before = panel.frozen(codes)
    assert np.array_equal(predicted, (before[:, None, :] & old.BIT[other, None]) != 0)
    branches = []
    for j, step in enumerate(other.T):
        # Each possible continuation starts from the identical eight-report state.
        fresh = deepcopy(learner)
        truth = report(predicted[:, j], y[step])
        fresh.update(codes[:, step].T, truth)
        branches.append(fresh.panel().frozen(codes))
    after = np.stack(branches, axis=1)
    return dict(live=live, conflicts=learner.conflict, mass=panel.count, yes=yes, leaders=leaders,
                split=split, simple=simple, before=before, after=after)


def checksum(data):
    h = sha256()
    for name in sorted(data):
        h.update(data[name].astype('<u2', copy=False).tobytes())
    return h.hexdigest()


def scenario(seen, other, data, i, p):
    offered = other[i, POOLS[p]]
    return dict(seen=int(seen[i]), pool=int(old.BIT[offered].sum()),
                yes=data['yes'][i, POOLS[p]].tolist(), count=int(data['mass'][i]),
                leaders=data['leaders'][i, POOLS[p]].tolist(),
                conflicts=data['conflicts'][i].tolist(), before=data['before'][i].tolist(),
                after=data['after'][i, POOLS[p]].tolist(), live=data['live'][i].tolist())


def reduce_splits(other, seen, target, data, examples=None):
    """Expected counts in twelfths. Keep the number of actual splits unscaled."""
    n = len(seen)
    a, b = data['split'], data['simple']
    conflicts = data['conflicts']
    z = dict(patterns=n, pools=70*n, held=280*n, no_fit=int((conflicts.min(axis=1) > 0).sum()),
             mass=int(data['mass'].sum()), single=int((data['mass'] == 1).sum()),
             all_tied=int((a == 15).sum()), leader_tied=int((b == 15).sum()),
             unique=int((SIZE[a] == 1).sum()), hidden=int(((a != 15) & (b == 15)).sum()))
    truth = np.uint16(old.BIT[target > 0].sum())
    practice_rows = np.nonzero((seen[:, None] & old.BIT) > 0)[1].reshape(n, 8)
    practice = np.packbits(target[practice_rows], axis=1, bitorder='big')[:, 0]
    split_weights, simple_weights = WEIGHTS[a], WEIGHTS[b]
    first, last = EARLY[a], LATE[a]
    for j, method in enumerate(READOUTS):
        # Convert 16-row error masks to one byte per continuation over the eight remaining rows.
        before = data['before'][:, j] ^ truth
        after = data['after'][:, :, j] ^ truth
        old_errors = (before[:, None] & old.BIT[other]) != 0
        new_errors = (after[:, :, None] & old.BIT[other][:, None, :]) != 0
        prior = np.packbits(old_errors, axis=1, bitorder='little')[:, 0]
        new = np.packbits(new_errors, axis=2, bitorder='little')[:, :, 0]
        empty = SIZE[prior[:, None] & ~POOL_MASK]
        errors = SIZE[new[:, POOLS] & ~POOL_MASK[:, None]]
        exact = (after[:, POOLS] == 0).astype(np.uint8)
        query = old_errors[:, POOLS].astype(np.uint8)
        z[method+'_None_held'] = int(empty.sum())*12
        z[method+'_None_exact'] = int((before == 0).sum())*70*12
        z[method+'_live'] = int(np.bitwise_count(data['live'][:, j] ^ practice).sum())
        # Metrics for the same selected rows under all three forecast rules.
        for key, values in [('held', errors), ('exact', exact), ('ask', query)]:
            stem = method+'_'
            z[stem+'First_'+key] = int(values[:, :, 0].sum())*12
            z[stem+'Last_'+key] = int(values[:, :, 3].sum())*12
            z[stem+'Uniform_'+key] = int(values.sum())*3
            for policy, weight in [('Split', split_weights), ('SplitFirst', first),
                                   ('SplitLast', last), ('Leaders', simple_weights)]:
                z[stem+policy+'_'+key] = int((values*weight).sum())
        uniform = errors.sum(axis=2, dtype=np.uint8)*3
        split = (errors*split_weights).sum(axis=2, dtype=np.uint8)
        for rival, values in [('Uniform', uniform), ('None', empty*12)]:
            z[method+'_better_'+rival] = int((split < values).sum())
            z[method+'_worse_'+rival] = int((split > values).sum())
        if examples is not None and j < 2:
            for name, test in [('help', split < uniform), ('hurt', split > uniform),
                               ('loss', split > empty*12)]:
                if test.any():
                    i, p = divmod(int(test.argmax()), 70)
                    examples[method+'_'+name] = scenario(seen, other, data, i, p)
    if examples is not None and not examples:
        examples['tie'] = scenario(seen, other, data, 0, 0)
    return z


def evaluate_task(codes, target, group):
    rows, seen = old.subsets(8)
    other = np.nonzero((seen[:, None] & old.BIT) == 0)[1].reshape(-1, 8)
    t = process_time()
    data = episodes(rows, other, codes, target)
    cost = dict(learning=process_time()-t)
    t = process_time()
    examples = {}
    result = dict(counts=reduce_splits(other, seen, target, data, examples), examples=examples,
                  sha256=checksum(data))
    # The evaluator recognizes the C91 ties where an old route took precedence.
    if group == 'NeitherDifferent':
        blocked = data['conflicts'][:, :2].min(axis=1) == 0
        result['blocked'] = reduce_splits(other[blocked], seen[blocked], target,
                                         {k: v[blocked] for k, v in data.items()})
    cost['scoring'] = process_time()-t
    return result, cost


def run_reader(job):
    seed, i, layout = job
    before = old.digest(layout)
    start = old.retained(layout, i)
    circuit = c91.connect(start['paths'])
    codes = c91.messages(start, circuit)[:3]
    tasks, cpu = [], Counter()
    for split, rule in product(range(3), old.RULES):
        target = old.goal(split, rule)
        group = old.group(start, split)
        data, cost = evaluate_task(codes, target, group)
        tasks.append(dict(split=split, rule=rule, group=group, target=''.join(map(str, target)), **data))
        cpu.update(cost)
    if circuit:
        circuit.update(c91.meanings(start, circuit))
    assert old.digest(layout) == before and old.retained(layout, i) == start
    return seed, dict(reader=i, start=start, circuit=circuit, tasks=tasks), cpu


def compare(current, previous):
    assert all(current[k] == previous[k] for k in ('reader', 'start', 'circuit'))
    for here, earlier in zip(current['tasks'], previous['tasks'], strict=True):
        assert all(here[k] == earlier[k] for k in ('split', 'rule', 'group', 'target'))
        z, ref = here['counts'], earlier['scores']['8']['counts']
        assert z['patterns'] == ref['subsets']
        assert z['Priority_live'] == ref['Cross_live']
        assert z['Priority_None_held'] == ref['Cross_held']*35*12
        assert z['Priority_None_exact'] == ref['Cross_exact']*70*12
        if 'blocked' in here:
            q = here['blocked']
            assert q['patterns'] == ref['old_clean']
            assert q['Priority_None_held'] == ref['clean_errors']*35*12


def aggregate(evidence):
    groups, layouts = defaultdict(Counter), defaultdict(Counter)
    for seed, readers in evidence.items():
        for reader in readers:
            for task in reader['tasks']:
                category = task['group']
                fit = 'Unavailable' if category == 'NeitherSame' else 'Representable'
                for name in ('All', fit, category):
                    groups[name].update(task['counts'])
                if 'blocked' in task:
                    groups['Blocked'].update(task['blocked'])
                layouts[seed].update(task['counts'])
    return dict(groups=groups, layouts=layouts)


def decide(groups, layouts):
    checks = {}
    for readout in ('Priority', 'Vote'):
        def gain(row, rival, query='Split'):
            return row[f'{readout}_{rival}_held']-row[f'{readout}_{query}_held']

        def improves(row):
            return all(gain(row, key) > 0 for key in ('None', 'Uniform', 'First'))

        main = groups['All']
        checks[readout] = dict(selection=improves(main) and all(gain(z, 'Uniform') >= 0 for z in layouts.values()),
           representable=improves(groups['Representable']), unavailable=improves(groups['Unavailable']),
           completions=all(gain(groups[k], 'Leaders') > 0 for k in ('All', 'Representable')),
           order=all(gain(main, v, 'Split'+v) > 0 for v in ('First', 'Last')))
    checks['voting'] = all(main[f'Vote_{p}_held'] < main[f'Priority_{p}_held'] for p in ('None', 'Split'))
    return checks


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'prior', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=6)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    blob = (args.base/'summary.json').read_bytes()
    assert sha256(blob).hexdigest() == old.C86
    source = json.loads(blob)['layouts']
    jobs = [(s, i, source[s]) for s in old.SEEDS for i in range(8)]
    evidence, cpu = defaultdict(list), defaultdict(Counter)
    with ProcessPoolExecutor(args.jobs) as pool:
        for seed, result, timing in pool.map(run_reader, jobs):
            evidence[seed].append(result)
            cpu[seed].update(timing)
            print(seed, result['reader']+1, 'of 8 readers complete', flush=True)
    blob = (args.prior/'evidence.json').read_bytes()
    assert sha256(blob).hexdigest() == PRIOR
    for seed, rows in json.loads(blob).items():
        for current, earlier in zip(evidence[seed], rows, strict=True):
            compare(current, earlier)
    data = aggregate(evidence)
    decision = decide(**data)
    summary = old.encode(dict(**data, decision=decision, readouts=READOUTS, policies=ASK, weight=12))
    detail = old.encode(evidence)
    viewer = Path(__file__).with_suffix('.html.in').read_text()
    viewer = viewer.replace('@SUMMARY@', summary).replace('@EVIDENCE@', detail)
    args.out.mkdir(parents=True)
    manifest = []
    for name, data in {'summary.json': summary, 'evidence.json': detail, 'resources.json': old.encode(cpu),
                       'comparison.html': viewer}.items():
        blob = (data+'\n').encode()
        (args.out/name).write_bytes(blob)
        manifest.append(f'{sha256(blob).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(manifest))
    print('C91 restored. Decisions', decision)


if __name__ == '__main__':
    main()
