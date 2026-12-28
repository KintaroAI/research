"""C91. Give frozen upper tables new inputs to construct a third message pair."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import process_time

import numpy as np

import transfer_pairs as old


C88 = '9e751c89ca9fa15387f067ce7c5f336a8c8d0efc5f67ddba910f18496ccff4a3'
ARMS = ('Select', 'Cross', 'Original')
NATIVE = [[0, 1], [2, 3]]


def wiring(demand, shuffled):
    """Use only the public addresses. Index four transmitted bits D0,D1,S0,S1."""
    a = min(sum(demand, []))
    d = next(j for j, pair in enumerate(demand) if a in pair)
    s = next(j for j, pair in enumerate(shuffled) if a in pair)
    if set(demand[d]) == set(shuffled[s]):
        return None
    return [[d, 2+(1-s)], [d, 2+s]]


def call(paths, links):
    """Invoke the two actual frozen upper tables. No raw input values."""
    outputs = []
    for d, s in zip(paths[0]['keys'], paths[1]['keys'], strict=True):
        messages = (d//2, d%2, s//2, s%2)
        u, v = [int(path['table'][2*messages[i]+messages[j]])
                for path, (i, j) in zip(paths, links, strict=True)]
        outputs.append(2*u+v)
    return outputs


def connect(paths):
    links = wiring(paths[0]['pairs'], paths[1]['pairs'])
    if links is None:
        return None
    return dict(links=links, cross=call(paths, links), original=call(paths, NATIVE))


def meanings(start, circuit):
    """Evaluation only, after training. Test both directions of each composed bit."""
    support = start['support']
    forbidden = [sorted(p) for x in start['paths'] for p in x['pairs']]
    missing, signs = [], []
    for shift in (1, 0):
        replies = [(x >> shift) & 1 for x in circuit['cross']]
        matches = []
        for split in old.SPLITS:
            for i, j in split:
                values = [row[i] ^ row[j] for row in product((0, 1), repeat=4)]
                if all(a ^ b == replies[0] for a, b in zip(values, replies, strict=True)):
                    matches.append([support[i], support[j]])
        assert len(matches) == 1 and matches[0] not in forbidden
        missing.append(matches[0])
        signs.append(replies[0])
    assert sorted(sum(missing, [])) == support
    assert circuit['original'] == [3*int(v) for v in start['old']]
    return dict(pairs=missing, signs=signs)


def messages(start, circuit):
    by_pair = [path['keys'] for path in start['paths']]
    if circuit:
        by_pair += [circuit['cross'], circuit['original']]
    return np.array(by_pair, dtype=np.int8)


def stream(rows, codes, target):
    """Deliver only message keys and one correctness bit for each method's forecast."""
    for row in rows.T:
        used = False

        def feedback(guess):
            nonlocal used
            assert not used and guess.shape == (3, len(row)) and guess.dtype == bool
            used = True
            return guess == target[row]

        yield codes[:, row], feedback
        assert used


class Selector:
    def __init__(self, n, indices):
        self.indices = indices
        self.banks = [old.Votes(n, 4) for _ in indices]
        self.batch = np.arange(n)

    def choose(self):
        return np.argmin([p.loss for p in self.banks], axis=0)

    def predict(self, inputs):
        pick = self.choose()
        predictions = np.stack([q.predict(inputs[i]) for q, i in zip(self.banks, self.indices, strict=True)])
        return pick, predictions[pick, self.batch]

    def update(self, inputs, answer):
        for q, i in zip(self.banks, self.indices, strict=True):
            q.update(inputs[i], answer)

    def freeze(self, codes):
        pick = self.choose()
        branches = np.stack([q.freeze(codes[i]) for q, i in zip(self.banks, self.indices, strict=True)])
        return pick, branches[pick, self.batch], branches


def train(n, observations, codes):
    eligible = len(codes) == 4
    select = Selector(n, [0, 1])
    cross = Selector(n, [0, 1, 2] if eligible else [0, 1])
    original = Selector(n, [0, 1, 3] if eligible else [0, 1])
    arms = (select, cross, original)
    guesses, reports, second, third = np.zeros((4, 3, n), dtype=np.uint16)
    for t, (signals, feedback) in enumerate(observations):
        picks, values = map(np.stack, zip(*(arm.predict(signals) for arm in arms), strict=True))
        result = feedback(values)
        guesses |= values*old.BIT[t]
        reports |= result*old.BIT[t]
        second |= (picks == 1)*old.BIT[t]
        third |= (picks == 2)*old.BIT[t]
        answers = values ^ ~result
        for arm, truth in zip(arms, answers, strict=True):
            arm.update(signals, truth)
    winners, final, branches = zip(*(arm.freeze(codes) for arm in arms), strict=True)
    # Removing either extra option must leave the original two readouts intact.
    for q in branches[1:]:
        assert np.array_equal(q[:2], branches[0])
    dc, sc = (q.loss for q in select.banks)
    if eligible:
        extra = [cross.banks[2].loss, original.banks[2].loss, branches[1][2], branches[2][2],
                 cross.banks[2].freeze(codes[2] ^ 2), cross.banks[2].freeze(codes[2] ^ 1)]
    else:
        extra = np.zeros((6, n), dtype=np.uint16)
    return np.vstack([guesses, reports, second, third, np.stack(final), np.stack(winners),
                      dc, sc, *extra]).astype('<u2', copy=False)


def measure(target, seen, k, trace, eligible):
    """Score only after all choices are frozen."""
    truth = np.uint16(old.BIT[target == 1].sum())
    rare = truth if truth.bit_count() == 4 else ~truth
    guesses, reports, second, third, final, pick = trace[:18].reshape(6, 3, -1)
    dl, sl, xl, ol, xout, oout, xflip, yflip = trace[18:]
    n = len(seen)
    held = ~seen
    errors = np.bitwise_count((final ^ truth) & held)
    selected = pick[1] == 2
    lowest = np.minimum(dl, sl)
    old_clean = lowest == 0
    z = dict(tasks=1, subsets=n, held=n*(16-k), shown=n*k, rare=int(np.bitwise_count(rare & held).sum()),
             eligible=n*eligible, old_clean=int(old_clean.sum()), old_tie=int((dl == sl).sum()),
             cross_clean=int((xl == 0).sum())*eligible, cross_tied=int((xl == lowest).sum())*eligible,
             more_conflicts=int((xl > lowest).sum())*eligible, extra=int(selected.sum()),
             control_extra=int((pick[2] == 2).sum()), live_extra=int(np.bitwise_count(third[1]).sum()),
             control_loss=int(ol.sum()), cross_loss=int(xl.sum()), demand_loss=int(dl.sum()),
             shuffled_loss=int(sl.sum()))
    for i, name in enumerate(ARMS):
        z[name+'_live'] = int((k-np.bitwise_count(reports[i])).sum())
        z[name+'_held'] = int(errors[i].sum())
        z[name+'_rare'] = int(np.bitwise_count((final[i] ^ truth) & held & rare).sum())
        z[name+'_exact'] = int((final[i] == truth).sum())
    assert np.array_equal(final[0, ~selected], final[1, ~selected])
    assert np.array_equal(final[1, selected], xout[selected])
    on, off = errors[1, selected], errors[0, selected]
    z.update(chosen=int(on.sum()), removed=int(off.sum()), helped=int((on < off).sum()),
             hurt=int((on > off).sum()), changed=int(np.bitwise_count((final[0] ^ final[1]) & held).sum()),
             forced=int(np.bitwise_count((xout ^ truth) & held).sum())*eligible,
             forced_exact=int((xout == truth).sum())*eligible,
             forced_control=int(np.bitwise_count((oout ^ truth) & held).sum())*eligible,
             clean_errors=int(errors[1, old_clean].sum()),
             clean_exact=int((final[1, old_clean] == truth).sum()),
             chosen_exact=int((xout[selected] == truth).sum()))
    for label, flipped in [('first', xflip), ('second', yflip)]:
        z[label+'_errors'] = int(np.bitwise_count((flipped[selected] ^ truth) & held[selected]).sum())
        z[label+'_changes'] = int(np.bitwise_count((flipped[selected] ^ xout[selected]) & held[selected]).sum())
    categories = ({'new': selected, 'tie': xl == lowest, 'old': xl > lowest} if eligible else
                  {'same': np.ones(n, dtype=bool)})
    examples = {}
    for label, mask in categories.items():
        if np.any(mask):
            j = int(mask.argmax())
            examples[label] = dict(seen=int(seen[j]), trace=trace[:, j].tolist())
    return dict(counts=z, examples=examples, sha256=sha256(trace.tobytes()).hexdigest())


def run_reader(item):
    seed, i, layout = item
    before = old.digest(layout)
    start = old.retained(layout, i)
    circuit = connect(start['paths'])
    codes = messages(start, circuit)
    tasks, cpu = [], Counter()
    for split, rule in product(range(3), old.RULES):
        y = old.goal(split, rule)
        scores = {}
        for k in old.BUDGETS:
            rows, seen = old.subsets(k)
            t = process_time()
            trace = train(len(rows), stream(rows, codes, y), codes)
            cpu['learning_and_freeze'] += process_time()-t
            t = process_time()
            scores[str(k)] = measure(y, seen, k, trace, circuit is not None)
            cpu['scoring'] += process_time()-t
        tasks.append(dict(split=split, rule=rule, target=''.join(map(str, y)),
                          group=old.group(start, split), scores=scores))
    if circuit:
        circuit.update(meanings(start, circuit))
    assert old.digest(layout) == before and old.retained(layout, i) == start
    return seed, dict(reader=i, start=start, circuit=circuit, tasks=tasks), cpu


def compare_prior(current, prior):
    """Open C88's results only for checks and the Direct reference after fitting."""
    assert current['start'] == prior['start'] and current['reader'] == prior['reader']
    for a, b in zip(current['tasks'], prior['tasks'], strict=True):
        assert all(a[key] == b[key] for key in ('split', 'rule', 'group', 'target'))
        for k, row in a['scores'].items():
            z = row['counts']
            ref = b['scores'][k]['counts']
            for key in ('tasks', 'subsets', 'held', 'shown', 'rare', 'Select_live', 'Select_held',
                        'Select_rare', 'Select_exact'):
                assert z[key] == ref[key]
            assert (z['demand_loss'], z['shuffled_loss']) == (ref['left_loss'], ref['right_loss'])
            z.update({key: value for key, value in ref.items() if key.startswith('Direct_')})


def assess(evidence):
    result = {}
    for k in map(str, old.BUDGETS):
        groups, layouts = defaultdict(Counter), defaultdict(Counter)
        for seed, readers in evidence.items():
            for reader in readers:
                availability = 'Eligible' if reader['circuit'] else 'Coincident'
                for item in reader['tasks']:
                    counts = item['scores'][k]['counts']
                    for name in ('All', availability, item['group']):
                        groups[name].update(counts)
                    layouts[seed].update(counts)
        result[k] = dict(groups=groups, layouts=layouts)
    return result


def decide(scores):
    groups = scores['groups']
    missing, full = groups['NeitherDifferent'], groups['All']
    def wins(z):
        return z['Cross_held'] < min(z['Select_held'], z['Original_held'])

    return dict(missing=wins(missing) and missing['Cross_exact'] > max(
                    missing['Select_exact'], missing['Original_exact']),
                layouts=all(wins(z) for z in scores['layouts'].values()),
                preserve=all(groups[name]['Cross_held'] <= min(groups[name]['Select_held'],
                    groups[name]['Original_held']) for name in ('Demand', 'Shuffled', 'Both')),
                direct=full['Cross_held'] < full['Direct_held'],
                use=full['chosen'] < full['removed'],
                flips=all(full[v+'_changes'] > 0 and full[v+'_errors'] > full['chosen']
                          for v in ('first', 'second')))


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base', 'prior', 'out'):
        parser.add_argument('--'+k, type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    blob = (args.base/'summary.json').read_bytes()
    assert sha256(blob).hexdigest() == old.C86
    source = json.loads(blob)['layouts']
    evidence, cpu = defaultdict(list), defaultdict(Counter)
    jobs = [(seed, j, source[seed]) for seed in old.SEEDS for j in range(8)]
    with ProcessPoolExecutor(args.jobs) as pool:
        for seed, row, t in pool.map(run_reader, jobs):
            evidence[seed].append(row)
            cpu[seed].update(t)
            if row['reader'] == 7:
                print(seed, 'complete with intact starts', flush=True)
    blob = (args.prior/'evidence.json').read_bytes()
    assert sha256(blob).hexdigest() == C88
    for seed, prior in json.loads(blob).items():
        for current, item in zip(evidence[seed], prior, strict=True):
            compare_prior(current, item)
    scores = assess(evidence)
    decision = decide(scores['8'])
    summary = old.encode(dict(scores=scores, decision=decision))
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
    print('Pinned C86 and C88. Primary decisions', decision)


if __name__ == '__main__':
    main()
