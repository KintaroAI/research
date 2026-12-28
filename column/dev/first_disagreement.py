"""C78. Two paid readers, one correctness bit, no event cues."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

from frozen_messages import base, six, pack, send, relations

SEEDS = ('7401', '7402', '7601', '7602')
POLICIES = ('Hold', 'Switch', 'Confirm', 'Count', 'Rank')
STREAMS = ('Clean', 'Quiet', 'FalseFamiliar', 'FalseFirst')
PIN = '0816404784f5b651299618aad2602cb2209048d44b30b5070c758196e8bb43fd'
N = range(8)


def save(bank):
    return [[i, [v[:] for v in c.counts], c.entries(), c.seen, bool(c.retired), c.balance,
             list(bank.keys[i])] for i, c in bank.cells.items()]


def example(scene, layout, mapping, bottom):
    raw = scene[:24]
    messages = send(bottom, raw)
    actual = relations([raw[k] for k in layout[:8]], 1)
    assert messages == actual
    return pack(mapping, messages, scene[24:]), relations(actual, 2)


def restore(case, bottom):
    """Recover the prior state from C76's recorded stream and decisions."""
    item = case['tasks']['Ambiguous']
    old = item['records']['Learned']
    banks = [six.Bank(z) for z in case['upper']]
    for t, bits in enumerate(item['sources']['practice'], 1):
        x, y = example(list(map(int, bits[:24]+bits[48:])), case['layout'], case['mapping'], bottom)
        for j, bank in enumerate(banks):
            guess, event = bank.predict(x, 2)
            assert old['trace'][j][t-1] == event
            bank.feedback(guess == y[j])
        if str(t) in old['stages']:
            stage = old['stages'][str(t)]
            assert six.core.observe(banks) == stage['before']
            for net, links in zip(banks, stage['links'], strict=True):
                net.reopen(links)
            assert six.core.observe(banks) == stage['after']
    assert six.core.observe(banks) == old['end'] and all(net.vote == 0 for net in banks)
    return [save(n) for n in banks]


def strongest(rows):
    return tuple((r[0], r[2]) for r in sorted(rows, key=lambda r: r[6], reverse=True)[:2])


def prove(rows, readers, j, mapping):
    """Evaluator only. Do not change a choice based on its supported rule."""
    assert len(readers) == 2
    for i, text in readers:
        cell = next(r for r in rows if r[0] == i)
        assert cell[3] >= 32 and text == '0110' and not cell[4]
        for h, expected in zip(cell[1], map(int, text), strict=True):
            assert h[expected] > 0 and h[1-expected] == 0
    targets = [base.INDEX[tuple(sorted((mapping[(j+u) % 8], mapping[(j+u+2) % 8])))]
               for u in (0, 4)]
    assert set(targets) == {i for i, _ in readers}
    return targets[0]


class Frozen:
    def __init__(self, pair, mode):
        self.pair = pair
        self.mode = mode
        self.pending = False
        self.position = 0

    def readers(self):
        return self.pair if self.position == 0 else self.pair[::-1]

    def report(self, bits, predictions, correct):
        a, b = predictions
        if self.mode == 'Hold' or a == b:
            return
        if not correct and (self.mode == 'Switch' or self.pending):
            self.position = 1-self.position
            self.pending = False
        else:
            self.pending = self.mode == 'Confirm' and not correct

    def info(self):
        return [self.readers()[0][0], int(self.pending), None, None]


class Updating(base.Contest):
    def __init__(self, state, mode):
        self.mode, self.vote, self.pending = mode, 0, None
        self.cells, self.keys = {}, {}
        for key, counts, text, age, down, reserve, priority in state:
            c = base.Local(True)
            c.counts = [v[:] for v in counts]
            c.table = [None if v == '.' else int(v) for v in text]
            c.seen = age
            c.retired = 'votes' if down else None
            c.balance = reserve
            self.cells[key], self.keys[key] = c, self.priority(c)
            assert list(self.keys[key]) == priority
        self.lead = max(self.keys, key=self.keys.get)
        assert save(self) == state
        self.reselect()

    def reselect(self):
        other = [i for i in self.cells if i != self.lead]
        self.second = (min(other, key=lambda i: self.cells[i].seen) if self.mode == 'Count'
                       else max(other, key=self.keys.get))

    def readers(self):
        return tuple((k, self.cells[k].entries()) for k in (self.lead, self.second))

    def report(self, bits, predictions, correct):
        self.pending = list(zip((self.lead, self.second), bits, strict=True)), predictions[0]
        self.feedback(correct)
        self.reselect()

    def info(self):
        return [self.lead, 0, self.cells[self.lead].balance, self.cells[self.lead].seen]


def predict(readers, x):
    a, b = readers
    u, v = base.patch(x, a[0]), base.patch(x, b[0])
    return (u, v), (int(a[1][u] == '1'), int(b[1][v] == '1'))


def draw(seed, source):
    used = {x[:24] for x in source['lower']}
    for task in source['tasks'].values():
        for rows in task['sources'].values():
            for r in rows:
                used.update((r[:24], r[24:48]))
    rng = Random('distinguish-'+seed)
    codes = [v for v in product((0, 1), repeat=8) if not sum(v) % 2]
    seen = [v for v in codes if sum(v[::2]) % 2 == 0]
    held = [v for v in codes if sum(v[::2]) % 2 == 1]
    learned = rng.sample(held, 8)
    reserved = [v for v in held if v not in learned]
    first = rng.randint(33, 96)
    dates = [first+d for d in (0, 129, 258, 259, 260, 261, 262, 263)]

    def make(z, start):
        ring = [start]
        for v in z[:7]:
            ring.append(ring[-1] ^ v)
        assert relations(ring, 1) == list(z)
        while True:
            raw = pack(source['layout'], ring, [rng.randrange(2) for _ in range(16)])
            if base.bits(raw) not in used:
                used.add(base.bits(raw))
                return base.bits(raw+[rng.randrange(2) for _ in range(16)])

    plain = [make(rng.choice(seen), rng.randrange(2)) for _ in range(512)]
    changes = [make(z, rng.randrange(2)) for z in learned]
    probes = {name: [make(z, i % 2) for z in group for i in N]
              for name, group in [('seen', seen), ('held', reserved)]}
    return dict(plain=plain, changes=changes, dates=dates, probes=probes)


def probe(nets, tests):
    state = [n.readers() for n in nets]
    result = dict(state=[n.info() for n in nets])
    for name, rows in tests.items():
        answers = bytearray()
        scores = [[0, 0] for _ in nets]
        for x, y in rows:
            for j, r in enumerate(state):
                _, (u, v) = predict(r, x)
                answers.append(2*u+v)
                scores[j][0] += u != y[j]
                scores[j][1] += v != y[j]
        result[name] = dict(errors=sum(s[0] for s in scores), by_cell=scores,
                            sha256=sha256(answers).hexdigest())
    return result


def milestones(dates):
    return dict(start=0, before=dates[0]-1, event1=dates[0], gap1=dates[1]-1,
                event2=dates[1], gap2=dates[2]-1,
                **{f'event{k+1}': t for k, t in enumerate(dates) if k >= 2}, end=512)


def play(mode, prior, pair, rows, tests, dates):
    changing = mode in ('Count', 'Rank')
    nets = [Updating(bank, mode) if changing else Frozen(p, mode)
            for bank, p in zip(prior, pair, strict=True)]
    checks = {t: name for name, t in milestones(dates).items()}
    stages = {'start': probe(nets, tests)}
    logs = [[] for _ in N]
    for t, (x, y, corrupt) in enumerate(rows, 1):
        choices = [n.readers() for n in nets]
        forecasts = [predict(c, x) for c in choices]
        for j, (net, readers, (bits, preds)) in enumerate(zip(nets, choices, forecasts, strict=True)):
            mistake = int(preds[0] != y[j])
            report = (not mistake) ^ corrupt
            net.report(bits, preds, report)
            logs[j].append([readers[0][0], readers[1][0], *preds, mistake, int(report), *net.info()])
        if t in checks:
            stages[checks[t]] = probe(nets, tests)
    if not changing:
        assert [n.pair for n in nets] == pair
    status = [save(n) for n in nets] if changing else None
    return dict(logs=logs, frozen=stages, final_banks=status)


def score(logs, targets, stages, dates):
    cells = []
    for log, wanted in zip(logs, targets, strict=True):
        initial = log[0][0] == wanted
        complete = [initial]+[r[6] == wanted for r in log]
        last = max((i for i, ok in enumerate(complete) if not ok), default=-1)+1
        cells.append(dict(initial=initial, first=complete.index(True) if any(complete) else None,
                          stable=last if last <= 512 else None, live=sum(r[4] for r in log),
                          switches=sum(r[0] != r[6] for r in log),
                          harm=sum(r[0] == wanted and r[6] != wanted for r in log),
                          event_errors=[log[t-1][4] for t in dates]))
    totals = {k: sum(v[k] for v in cells) for k in ('live', 'switches', 'harm')}
    totals['events'] = [sum(r['event_errors'][i] for r in cells) for i in N]
    totals['seen'] = {k: p['seen']['errors'] for k, p in stages.items()}
    totals['held'] = {k: p['held']['errors'] for k, p in stages.items()}
    totals['cells'] = cells
    return totals


def decision(stats):
    clean, false = stats['Clean'], stats['FalseFirst']
    switch, wait = clean['Switch'], clean['Confirm']
    familiar = all(not v['switches'] and not v['live'] for v in
                   (stats[k]['Switch'] for k in ('Quiet', 'FalseFamiliar')))
    perfect = all(not v for k, v in switch['held'].items() if k not in ('start', 'before'))
    preserve = all(not any(r['Switch']['seen'].values()) and
                   r['Switch']['live'] == (sum(r['Switch']['events']) if k in ('Clean', 'FalseFirst') else 0)
                   for k, r in stats.items())
    clean_gain = all(clean[k]['live'] > switch['live'] and
                     all(clean[k]['held'][m] >= switch['held'][m]+896 for m in ('event1', 'gap1'))
                     and clean[k]['held']['end'] >= switch['held']['end'] for k in ('Count', 'Rank'))
    stress = false['Confirm']
    safe = (stress['harm'] < false['Switch']['harm'] and stress['live'] <= false['Switch']['live']
            and stress['held']['end'] == false['Switch']['held']['end'] == 0
            and all(not any(v['Confirm']['seen'].values()) and
                    v['Confirm']['live'] == (sum(v['Confirm']['events']) if k in ('Clean', 'FalseFirst') else 0)
                    for k, v in stats.items()))
    return dict(repaired=perfect, familiar=familiar and preserve, gain=clean_gain,
                final_gain=all(switch['held']['end'] < clean[k]['held']['end'] for k in ('Count', 'Rank')),
                trust=false['Switch']['harm'] == 0, confirm=safe,
                confirm_cost=wait['live']-switch['live'])


def run(seed, source):
    lower = tuple((k, table) for k, table, *_ in source['bottom']['end']['leaders'])
    initial = restore(source, lower)
    selected = [strongest(v) for v in initial]
    targets = [prove(rows, pair, j, source['mapping']) for j, (rows, pair) in
               enumerate(zip(initial, selected, strict=True))]
    samples = draw(seed, source)
    dates = samples['dates']

    def transform(s):
        return example(list(map(int, s)), source['layout'], source['mapping'], lower)
    plain = list(map(transform, samples['plain']))
    changes = dict(zip(dates, map(transform, samples['changes']), strict=True))
    tests = {k: list(map(transform, v)) for k, v in samples['probes'].items()}
    stats, trials = {}, {}
    for task in STREAMS:
        context = task in ('Clean', 'FalseFirst')
        rows = [(*(changes.get(i, v) if context else v), task.startswith('False') and i == dates[0])
                for i, v in enumerate(plain, 1)]
        stats[task], trials[task] = {}, {}
        for mode in POLICIES:
            record = play(mode, initial, selected, rows, tests, dates)
            trials[task][mode] = record
            stats[task][mode] = score(record['logs'], targets, record['frozen'], dates)
    assert lower == tuple((k, t) for k, t, *_ in source['bottom']['end']['leaders'])
    return dict(streams=stats, decision=decision(stats)), dict(initial=initial, selected=selected,
                targets=targets, samples=samples, trials=trials)


def viewer(summary, evidence):
    data = {}
    for seed, e in evidence.items():
        routes = {}
        for task, trials in e['trials'].items():
            routes[task] = {k: dict(logs=v['logs'], frozen=v['frozen']) for k, v in trials.items()}
        data[seed] = dict(dates=e['samples']['dates'], trials=routes, summary=summary[seed],
                          targets=e['targets'], initial=e['initial'], selected=e['selected'])
    return Path(__file__).with_suffix('.html.in').read_text().replace('@DATA@', base.data(data))


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    raw = (args.base/'evidence.json').read_bytes()
    assert sha256(raw).hexdigest() == PIN
    original = json.loads(raw)
    scores, data = {}, {}
    for seed in SEEDS:
        scores[seed], data[seed] = run(seed, original[seed])
        print(seed, scores[seed]['decision'], flush=True)
    args.out.mkdir(parents=True)
    hashes = []
    for name, text in [('summary.json', base.data(scores)), ('evidence.json', base.data(data)),
                       ('comparison.html', viewer(scores, data))]:
        payload = (text+'\n').encode()
        (args.out/name).write_bytes(payload)
        hashes.append(f'{sha256(payload).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(hashes))


if __name__ == '__main__':
    main()
