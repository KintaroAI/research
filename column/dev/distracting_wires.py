"""C97. Search among six unlabeled signals, then teach separate readouts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
from time import process_time

import numpy as np

import transfer_pairs as old
import crossed_pairs as cross
import unfamiliar_messages as clean

C96 = '563df222e82c5ff9c124b52e09fcf3ab5ea8bb781e5940e09506787737cfa936'
SLOTS = tuple(combinations(range(6), 2))
OPTIONS = tuple(product(range(15), repeat=2))
DISJOINT = tuple(tuple(k for k, p in enumerate(SLOTS) if set(p).isdisjoint(s)) for s in SLOTS)
WINDOWS = clean.LENGTHS
KINDS = clean.KINDS
TRIALS = {'reused': range(16), 'fresh': range(16, 32)}
RULES = ('Novel', 'Echo', 'Twice', 'Both')
METHODS = (*RULES, 'MatchedNovel', 'MatchedEcho', 'Uniform', 'Select', 'Cross', 'Clean')
MASK = (1 << 720)-1


class Search:
    """Only two observation flags per comparison persist from one scene to the next."""
    def __init__(self):
        self.same = self.different = 0

    def observe(self, wires, answers, ops):
        reference = (0, *wires, *answers)
        left, right = [[op(wires[a], wires[b]) for a, b in SLOTS] for op in ops]
        differences = [v != r for v in left+right for r in reference]
        differences.extend(left[i] != right[j] for i, j in OPTIONS)
        differences.extend(ops[0](left[i], right[j]) != answers[0] for i, j in OPTIONS)
        value = sum(int(flag) << i for i, flag in enumerate(differences))
        self.same |= MASK ^ value
        self.different |= value

    def select(self):
        assert self.same | self.different == MASK
        changed = self.same & self.different
        unseen = [((changed >> (9*k)) & 511) == 511 for k in range(30)]
        distinct = [(changed >> (270+n)) & 1 for n in range(225)]
        corroborated = [not ((changed >> (495+n)) & 1) for n in range(225)]
        # The opposite operation has already been called on each of the
        # six disjoint pairs. A fixed complement is equivalent here.
        left = [sum(distinct[15*i+k] for k in DISJOINT[i]) < 6 for i in range(15)]
        right = [sum(distinct[15*k+j] for k in DISJOINT[j]) < 6 for j in range(15)]
        options = {name: [] for name in RULES}
        for n, (i, j) in enumerate(OPTIONS):
            if unseen[i] and unseen[15+j] and distinct[n]:
                options['Novel'].append(n)
                if corroborated[n]:
                    options['Echo'].append(n)
                if left[i] and right[j]:
                    options['Twice'].append(n)
                    if corroborated[n]:
                        options['Both'].append(n)
        return options

    def checkpoint(self):
        choices = self.select()
        return dict(same=f'{self.same:0180x}', different=f'{self.different:0180x}',
                    picks={k: v[0] if v else None for k, v in choices.items()},
                    counts={k: len(v) for k, v in choices.items()})


def discover(observations, ops):
    search = Search()
    snapshots = []
    for t, (wires, answers) in enumerate(observations, 1):
        search.observe(wires, answers, ops)
        if t in WINDOWS:
            snapshots.append(search.checkpoint())
    assert len(snapshots) == len(WINDOWS)
    return snapshots


def source(layout, reader):
    """Environment only. The opposite reader depends on the other four ring inputs."""
    start = old.retained(layout, reader)
    opposite = layout['order'].index((layout['order'][reader]+4) % 8)
    other = old.retained(layout, opposite)
    assert set(start['support']).isdisjoint(other['support'])
    return dict(start=start, opposite=opposite, other=other['paths'][0])


def shuffle(seed, kind, trial, reader):
    order = Random(f'wire-{seed}-{kind}-{trial}-{reader}').sample(range(4), 4)
    slots = Random(f'insert-{seed}-{kind}-{trial}-{reader}').sample(range(6), 2)
    it = iter(order)
    return [4+slots.index(j) if j in slots else next(it) for j in range(6)]


def signals(item, frames, order, ops):
    for x in frames:
        raw = [int(table[int(x[a]+x[b], 2)]) for path in (*item['start']['paths'], item['other'])
               for table, (a, b) in zip(path['tables'], path['pairs'], strict=True)]
        answers = tuple(op(raw[2*i], raw[2*i+1]) for i, op in enumerate(ops))
        yield tuple(raw[k] for k in order), answers


def recover(args):
    """Reproduce C96 in a separate diagnostic. Never reveal its choices or wire IDs."""
    before = process_time()
    seed, layout, forbidden, prior = args
    starts = [source(layout, r) for r in range(8)]
    assert [s['start'] for s in starts] == prior['starts']
    old_streams = {(q['kind'], q['trial']): q for q in prior['episodes']}
    streams = []
    for group, trials in TRIALS.items():
        for kind, trial in product(KINDS, trials):
            frames = clean.observations(seed, kind, trial, forbidden)
            records = []
            for r, item in enumerate(starts):
                paths = item['start']['paths']
                ops = tuple(clean.frozen(p['table']) for p in paths)
                order = shuffle(seed, kind, trial, r)
                states = discover(signals(item, frames, order, ops), ops)
                short = [w for w in order if w < 4]
                base = clean.discover(clean.signals(paths, frames, short, ops), ops)
                if group == 'reused':
                    previous = old_streams[kind, trial]
                    assert frames == previous['scenes']
                    assert dict(order=short, **base) == previous['records'][r]
                records.append(dict(order=order, states=states, clean=base['picks']))
            streams.append(dict(group=group, kind=kind, trial=trial, frames=frames, records=records))
    return seed, dict(starts=starts, streams=streams), process_time()-before


def translate(index, order):
    """Map an observed assignment back to the evaluator's coordinate system."""
    if index is None:
        return None
    ids = [SLOTS.index(tuple(sorted((order[a], order[b])))) for a, b in SLOTS]
    i, j = OPTIONS[index]
    return 15*ids[i]+ids[j]


def clean_index(index, order):
    if index is None:
        return None
    core = [v for v in order if v < 4]
    k = clean.translate(index, core)
    i, j = [SLOTS.index(clean.PAIRS[p]) for p in clean.OPTIONS[k]]
    return 15*i+j


def variation(value):
    """A common index for four equally likely pairs of *unsigned* nuisance parities."""
    return 2*((value >> 2).bit_count() % 2)+(value & 3).bit_count() % 2


def domain(item):
    """Evaluator only. Reduce 16 opposite raw assignments to four messages.

    Every sender has its actual learned sign. Compress only after verifying
    all 16 outputs. This is for scoring, never for deciding a connection.
    """
    first, second = item['other']['tables']
    variants = [None]*4
    seen = [0]*4
    for raw in range(16):
        v = variation(raw)
        answer = int(first[raw//4]), int(second[raw % 4])
        assert variants[v] in (None, answer)
        seen[v] += 1
        variants[v] = answer
    assert seen == [4]*4 and len(set(variants)) == 4
    rows = []
    for i in range(16):
        core = [bit for p in item['start']['paths'] for bit in divmod(p['keys'][i], 2)]
        for value in variants:
            rows.append((*core, *value))
    return rows


def profile(item):
    start = item['start']
    paths = start['paths']
    assert all(p['table'][1] == p['table'][2] for p in paths)
    ops = [clean.frozen(p['table']) for p in paths]
    circuit = cross.connect(paths)
    wanted = [v for v in circuit['cross'] for _ in range(4)] if circuit else None
    rows = domain(item)
    answers = [int(start['old'][r//4]) for r in range(64)]
    for k, op in enumerate(ops):
        assert [op(x[2*k], x[2*k+1]) for x in rows] == answers
    left, right = [[[op(x[i], x[j]) for x in rows] for i, j in SLOTS] for op in ops]
    keys = []
    exact, echo, changed = [], [], []
    for n, (i, j) in enumerate(OPTIONS):
        pairs = list(zip(left[i], right[j], strict=True))
        code = [2*u+v for u, v in pairs]
        keys.append(clean.renumber(code))
        if clean.orientation(code, wanted) is not None:
            exact.append(n)
        if len({ops[0](u, v) ^ y for (u, v), y in zip(pairs, answers, strict=True)}) == 1:
            echo.append(n)
        if any(len(set(code[k:k+4])) != 1 for k in range(0, 64, 4)):
            changed.append(n)
    target = clean.renumber(wanted) if wanted else '-'
    assert bool(exact) == bool(circuit)
    assert all(keys[v] == target for v in exact)
    base = ''.join(clean.renumber(p['keys']) for p in paths)
    return dict(base=base, keys=keys, exact=exact, echo=echo, changed=changed, cross=target)


@cache
def practice():
    rows, _ = old.subsets(8)
    rng = Random('practice-97')
    draws = [rng.getrandbits(4) for _ in range(rows.size)]
    record = ''.join(format(x, 'x') for x in draws)
    choices = np.asarray(list(map(variation, draws)), dtype=np.uint8).reshape(rows.shape)
    return record, choices


def examples(inputs, rows, target):
    for t in range(8):
        used = False

        def feedback(guess):
            nonlocal used
            assert not used and guess.dtype == bool and guess.shape == (len(rows),)
            used = True
            return guess == target[rows[:, t]]

        yield inputs[:, :, t], feedback
        assert used


def transfer(inputs, maps, split, rule):
    """Eight correctness bits for each subset. Score all four held nuisance values."""
    target = old.goal(split, rule)
    rows, seen = old.subsets(8)
    model = cross.Selector(len(rows), range(len(maps)))
    live = 0
    for codes, feedback in examples(inputs, rows, target):
        _, prediction = model.predict(codes)
        correct = feedback(prediction)
        live += int((~correct).sum())
        model.update(codes, prediction ^ ~correct)
    winner = model.choose()
    a, b = model.banks[:2]
    base = np.where(b.loss < a.loss, b.freeze(maps[1][:, 0]), a.freeze(maps[0][:, 0]))
    if len(maps) == 3:
        extra = np.stack([model.banks[2].freeze(maps[2][:, k]) for k in range(4)])
        final = np.where(winner == 2, extra, base)
    else:
        final = np.broadcast_to(base, (4, len(rows)))
    y = np.uint16(old.BIT[target == 1].sum())
    held = ~seen
    before, after = (base ^ y) & held, (final ^ y) & held
    unstable = np.bitwise_or.reduce(final ^ final[0], axis=0) & held
    return dict(live=live, held=int(np.bitwise_count(after).sum()),
                fixed=int(np.bitwise_count(before & ~after).sum()),
                lost=int(np.bitwise_count(after & ~before).sum()),
                sensitive=int(np.bitwise_count(unstable).sum()), extra=int((winner == 2).sum()),
                exact=int(np.all(final == y, axis=0).sum()))


def evaluate(args):
    t = process_time()
    pair, code = args
    rows, _ = old.subsets(8)
    original = np.asarray(list(map(int, pair)), dtype=np.uint8).reshape(2, 16)
    maps = [np.broadcast_to(p[:, None], (16, 4)) for p in original]
    if code != '-':
        maps.append(np.asarray(list(map(int, code)), dtype=np.uint8).reshape(16, 4))
    inputs = np.stack([x[rows, practice()[1]] for x in maps])
    scores = [transfer(inputs, maps, j, f) for j, f in product(range(3), old.RULES)]
    return pair, code, scores, process_time()-t


def totals(item, spec, scores, reference):
    """Aggregate transfer only after reconnection. Keep exact C91 checks per task."""
    assert item['start'] == reference['start']
    by_code = {}
    for key in sorted(set(spec['keys']) | {'-'}):
        result = Counter()
        for task, (split, rule) in enumerate(product(range(3), old.RULES)):
            prior = reference['tasks'][task]
            assert (prior['split'], prior['rule']) == (split, rule)
            assert old.group(item['start'], split) == prior['group']
            v = scores[key][task]
            for comparator, code in [('Select', '-'), ('Cross', spec['cross'])]:
                if key == code:
                    expected = prior['scores']['8']['counts']
                    for field in ['held', 'live', 'exact']:
                        assert v[field] == expected[comparator+'_'+field]*(4 if field == 'held' else 1)
                    assert v['sensitive'] == 0
            result.update(v)
            diff = v['held']-scores['-'][task]['held']
            assert diff == v['lost']-v['fixed']
            result.update(missing=v['held']*(prior['group'] == 'NeitherDifferent'),
                          worse_tasks=int(diff > 0), better_tasks=int(diff < 0))
        by_code[key] = dict(result)
    return by_code


def actions(record, w):
    order = record['order']
    core = clean_index(record['clean'][w], order)
    picked = {rule: translate(n, order) for rule, n in record['states'][w]['picks'].items()}
    return dict(**picked, Clean=core)


def records(layouts, group, kind):
    for seed, layout in layouts.items():
        for r, spec in enumerate(layout['profiles']):
            for stream in layout['streams']:
                if (stream['group'], stream['kind']) == (group, kind):
                    yield seed, spec, layout['totals'][r], stream['records'][r]


def summarize(cases, w):
    stats = Counter()
    counts = {name: Counter() for name in (*RULES, 'Clean')}
    methods = {m: Counter() for m in METHODS}
    layouts = {seed: Counter() for seed in old.SEEDS}
    for seed, spec, table, record in cases:
        possible = bool(spec['exact'])
        chosen = actions(record, w)
        active = chosen['Both'] is not None
        stats.update(cases=1, eligible=int(possible), changed=int(chosen['Twice'] != chosen['Both']))
        for name, n in chosen.items():
            found = n is not None
            right = n in spec['exact']
            counts[name].update(active=int(found), correct=int(right), false=int(found and not possible),
                                wrong=int(found and not right), changed=int(n in spec['changed']),
                                masked=int(n in spec['changed'] and n in spec['echo']))
        if active:
            assert chosen['Novel'] is not None and chosen['Echo'] is not None
        key = {name: '-' if n is None else spec['keys'][n] for name, n in chosen.items()}
        key.update(Select='-', Cross=spec['cross'], MatchedNovel=key['Novel'] if active else '-',
                   MatchedEcho=key['Echo'] if active else '-', Uniform='uniform' if active else '-')
        for method in METHODS:
            code = key[method]
            weight = 1 if code == 'uniform' else 225
            row = table[code]
            methods[method].update({k: weight*v for k, v in row.items()})
            methods[method]['added'] += int(code != '-')
            layouts[seed][method] += weight*row['held']
    held = 225*stats['cases']*24*clean.SCENES*4
    missing = 225*stats['eligible']*8*clean.SCENES*4
    size = stats['cases']//6
    budget = dict(scenes=WINDOWS[w], old_calls=8*WINDOWS[w], proposals=30*WINDOWS[w],
                  confirmations=225*WINDOWS[w], comparisons=720*WINDOWS[w], flags=1440,
                  witness_tests=180, assignments=225, per_layout=size)
    a = methods['Both']['held']
    checks = dict(safe=counts['Both']['wrong'] == 0,
                  coverage=10*counts['Both']['correct'] >= 9*stats['eligible'],
                  within=100*(a-methods['Cross']['held']) <= held,
                  layouts=all(z['Both'] < z['Uniform'] for z in layouts.values()))
    for rival in ('MatchedNovel', 'MatchedEcho', 'Uniform'):
        assert methods[rival]['added'] == methods['Both']['added']
        checks[rival] = 50*(methods[rival]['held']-a) >= held
    return dict(stats=stats, counts=counts, methods=methods, layouts=layouts, budget=budget,
                denominator=held, missing=missing, tests=checks, passed=all(checks.values()))


def summary(layouts):
    results = {}
    for name in TRIALS:
        results[name] = {}
        for kind in KINDS:
            bundle = list(records(layouts, name, kind))
            results[name][kind] = {str(t): summarize(bundle, i) for i, t in enumerate(WINDOWS)}
    passed = {kind: all(results[g][kind]['32']['passed'] for g in TRIALS) for kind in KINDS}
    return dict(results=results, passed=passed)


def presentation(layouts):
    """Omit proof flags and subset-level scores from the standalone viewer."""
    result = {}
    for seed, item in layouts.items():
        frames = []
        for stream in item['streams']:
            traces = []
            for record in stream['records']:
                slim = [{k: q[k] for k in ('picks', 'counts')} for q in record['states']]
                traces.append(dict(record, states=slim))
            frames.append(dict(stream, records=traces))
        result[seed] = dict(item, streams=frames)
    return result


def run(base, prior, clean_folder, jobs):
    layouts = clean.pinned(base/'summary.json', old.C86)['layouts']
    scenes = clean.pinned(base/'evidence.json', clean.HISTORY)
    c96 = clean.pinned(clean_folder/'evidence.json', C96)
    streams, cpu = {}, Counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        runs = [(k, layouts[k], set(scenes[k]['stream']), c96[k]) for k in old.SEEDS]
        for seed, data, elapsed in pool.map(recover, runs):
            streams[seed] = data
            cpu['search'] += elapsed
            print('Collected', seed, 'both groups and both scene types')
        assert layouts == clean.pinned(base/'summary.json', old.C86)['layouts']
        # Only now open references for checking transfer.
        reference = clean.pinned(prior/'evidence.json', clean.PRIOR)
        pairs = set()
        scores = {}
        for item in streams.values():
            item['profiles'] = [profile(start) for start in item['starts']]
            for spec in item['profiles']:
                pairs.update((spec['base'], code) for code in spec['keys']+['-'])
        print(len(pairs), 'distinct voting problems with 24 tasks each')
        for pair, key, results, elapsed in pool.map(evaluate, sorted(pairs)):
            scores.setdefault(pair, {})[key] = results
            cpu['evaluation'] += elapsed
        cpu['classes'] = len(pairs)
    for seed, item in streams.items():
        item['totals'] = []
        for r, (start, spec) in enumerate(zip(item['starts'], item['profiles'], strict=True)):
            table = totals(start, spec, scores[spec['base']], reference[seed][r])
            uniform = Counter()
            for code in spec['keys']:
                uniform.update(table[code])
            table['uniform'] = dict(uniform)
            item['totals'].append(table)
    proof = dict(layouts=streams, practice=practice()[0], scores=scores)
    return proof, summary(streams), dict(cpu)


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'prior', 'clean', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=3)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    evidence, scores, cpu = run(args.base, args.prior, args.clean, args.jobs)
    page = Path(__file__).with_suffix('.html.in').read_text()
    assert page.count('@DATA@') == 1
    data = old.encode(dict(layouts=presentation(evidence['layouts']), **scores))
    args.out.mkdir(parents=True)
    contents = {'summary.json': old.encode(scores), 'evidence.json': old.encode(evidence),
                'comparison.html': page.replace('@DATA@', data), 'resources.json': old.encode(cpu)}
    lines = []
    for name, value in contents.items():
        raw = (value+'\n').encode()
        (args.out/name).write_bytes(raw)
        lines.append(f'{sha256(raw).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(lines))
    print(cpu)
    for kind in KINDS:
        print(kind, scores['passed'][kind], [scores['results'][k][kind]['32']['tests'] for k in TRIALS])


if __name__ == '__main__':
    main()
