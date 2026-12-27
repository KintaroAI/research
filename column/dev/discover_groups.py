"""C36. Discover useful action groups from a single bit after each six-call trial."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import sqrt
from pathlib import Path

from balanced_groups import open_source, original_tiles, report
from frozen_tiles import Stream, MARKS, call, execute, transform

CONTEXTS = ('gC', 'gAC', 'BgC')
TARGETS = ('AB', 'BA', 'AAA', 'AAB')
CUTS = (64, 256, 640, 1280)
RULES = ('Pooled', 'Separate', 'Pairs', 'Shuffled')
SYMMETRIES = ('', 'A', 'AA', 'AAA', 'B', 'AB', 'AAB', 'AAAB')


def compile_links(links, path):
    """Compose learned copy links. Store one lookup from the original input."""
    perm = tuple(range(36))
    for token in path:
        step = links[token]
        if sorted(step) != list(range(36)):
            raise ValueError('Only tile permutations can be compiled')
        perm = tuple(perm[j] for j in step)
    return perm


def rank(path):
    return len(path), path


class Bank:
    """Score only substrings already observed. No teacher paths or location hints."""
    def __init__(self, links, rule):
        self.links = links
        self.rule = rule
        self.names = {}
        self.cache = {}
        self.counts = {}
        self.n = self.successes = self.windows = 0

    def record(self, path, hit):
        counts = Counter()
        for length in range(1, len(path)+1):
            if self.rule == 'Pairs' and length != 2:
                continue
            for start in range(len(path)-length+1):
                key = path[start:start+length]
                if key not in self.cache:
                    group = key
                    if self.rule in ('Pooled', 'Shuffled'):
                        group = length, compile_links(self.links, key)
                    self.cache[key] = group
                    self.names[group] = min(key, self.names.get(group, key))
                counts[self.cache[key]] += 1
                self.windows += 1
        self.n += 1
        self.successes += hit
        for group, k in counts.items():
            stats = self.counts.setdefault(group, [0, 0, 0])
            stats[0] += k
            stats[1] += k*k
            stats[2] += hit*k

    def selection(self):
        n, y = self.n, self.successes
        rows = []
        for group, (x, xx, xy) in self.counts.items():
            scale = sqrt((n*xx-x*x) * (n*y-y*y))
            rows.append((self.names[group], (n*xy-x*y)/scale if scale else 0.))
        rows.sort(key=lambda r: (-r[1], rank(r[0])))
        winner, score = rows[0]
        return dict(winner=winner, score=score, ties=sum(v == score for _, v in rows),
                    runners=rows[1:4], candidates=len(rows), windows=self.windows)


def fit(links, paths, hits, shuffled):
    banks = {rule: Bank(links, rule) for rule in RULES}
    stages = {}
    for i, (path, hit, sham) in enumerate(zip(paths, hits, shuffled, strict=True), 1):
        for rule, bank in banks.items():
            bank.record(path, sham if rule == 'Shuffled' else hit)
        if i in CUTS:
            stages[str(i)] = {k: b.selection() for k, b in banks.items()}
    return stages


def evaluate(skills, trials, winner):
    group = compile_links(skills, winner)
    result = dict(winner=winner, grid=group)
    for context in CONTEXTS:
        left, right = context.split('g')
        boards = []
        for tile in trials:
            x = execute(skills, left, tile)[-1] if left else tile
            y = call(group, x)
            assert y == execute(skills, winner, x)[-1]
            boards.append(y)
        answers = []
        for y, donor in zip(boards, boards[1:] + boards[:1], strict=True):
            answers.append([y, execute(skills, right, y)[-1], execute(skills, right, donor)[-1]])
        result[context] = answers
    return result


def cohort(data, seen):
    seed = data['seed']
    skills, buttons = data['skills'], data['buttons']
    before = json.dumps(skills)
    stream = Stream(3600+seed)
    stream.seen = seen
    rng = stream.rng
    paths = [''.join(p) for p in product('AB', repeat=6)]*20
    rng.shuffle(paths)
    trials = [[p, stream.tile(rng.choice(MARKS))] for p in paths]
    tiles = stream.probes()
    targets = rng.sample(TARGETS, len(TARGETS))
    cues = {}
    for cue, target in zip('uvwq', targets, strict=True):
        # The world alone knows the replacement span. The explorer uses the
        # same balanced action schedule for every cue, with no segment marks.
        m = len(target)
        starts_by_path = {}
        for path in sorted(set(paths)):
            offsets = list(range(7-m))*(20//(7-m))
            rng.shuffle(offsets)
            starts_by_path[path] = offsets
        starts, hits = [], []
        for path, tile in trials:
            output = execute(skills, path+'C', tile)[-1]
            i = starts_by_path[path].pop()
            goal = transform(tile, path[:i]+target+path[i+m:]+'C', buttons)
            starts.append(i)
            hits.append(int(goal == output))
        sham = rng.sample(hits, len(hits))
        snapshots = fit(skills, paths, hits, sham)
        choices = {k: v['winner'] for k, v in snapshots[str(CUTS[-1])].items()}
        choices.update(Constant='AB', Given=target)
        tests = {k: evaluate(skills, tiles, path) for k, path in choices.items()}
        cues[cue] = dict(target=target, starts=starts, hits=hits, shuffled=sham,
                         snapshots=snapshots, tests=tests)
    assert json.dumps(skills) == before
    for tile in tiles:
        for primitive in 'ABC':
            assert call(skills[primitive], tile) == transform(tile, primitive, buttons)
    return dict(seed=seed, skills=skills, buttons=buttons, trials=trials, tiles=tiles, cues=cues)


def score(row):
    tiles, buttons = row['tiles'], row['buttons']
    n = len(tiles)
    assert n == 192 and len(row['cues']) == 4
    by_cue, transfer, progression = {}, Counter(), {}
    for context in CONTEXTS:
        for tile in tiles:
            assert len({transform(tile, context.replace('g', target), buttons)
                        for target in TARGETS}) == 4
    passed = True
    for cue, rec in row['cues'].items():
        target = rec['target']
        routes = {}
        for context in CONTEXTS:
            prefix, suffix = context.split('g')
            intermediates = [transform(x, prefix+target, buttons) for x in tiles]
            expected = [transform(x, suffix, buttons) for x in intermediates]
            donors = expected[1:] + expected[:1]
            assert all(a != b for a, b in zip(expected, donors, strict=True))
            routes[context] = {}
            for rule, t in rec['tests'].items():
                answers = t[context]
                totals = dict(board=sum(x[0] == y for x, y in zip(answers, intermediates, strict=True)),
                              exact=sum(x[1] == y for x, y in zip(answers, expected, strict=True)),
                              donor=sum(x[2] == y for x, y in zip(answers, donors, strict=True)))
                routes[context][rule] = totals
                if rule == 'Given':
                    assert min(totals.values()) == n
                if rule == 'Pooled':
                    passed &= min(totals.values()) == n
                if context != 'gC':
                    transfer[rule] += totals['exact']
        for at, table in rec['snapshots'].items():
            for rule, selection in table.items():
                match = (len(selection['winner']) == len(target) and
                         compile_links(row['skills'], selection['winner']) ==
                         compile_links(row['skills'], target))
                progression.setdefault(at, Counter())[rule] += int(match)
                if rule == 'Pooled' and at == str(CUTS[-1]):
                    passed &= match and selection['ties'] == 1
        by_cue[cue] = dict(target=target, positives=sum(rec['hits']), scores=routes,
                            final=rec['snapshots'][str(CUTS[-1])])
    passed &= transfer['Pooled'] > max(transfer[k] for k in ('Shuffled', 'Constant', 'Pairs'))
    return dict(seed=row['seed'], by_cue=by_cue, progression=progression,
                transfer=transfer, trials=n*8, passed=passed,
                pooling_lead=transfer['Pooled'] > transfer['Separate'])


def run(tiles, balanced, out):
    if not __debug__:
        raise RuntimeError('Verification requires Python assertions')
    old = open_source(tiles/'evidence.json')
    raw = (balanced/'evidence.json').read_bytes()
    if sha256(raw).hexdigest() != '75c8d6afc5befe23dcc740993176eaf826df2fee49e6af939d46df7837fb8f5c':
        raise ValueError('Check C35 archive identity')
    prior = json.loads(raw)
    assert len(prior) == 2 and all(item['passed'] for item in report(prior))
    layouts = [x for row in old for x in original_tiles(row)]
    for row in prior:
        layouts.extend(row['tiles'])
        layouts.extend(x for _, x in row['lessons'])
    seen = {transform(x, path, ()) for x in layouts for path in SYMMETRIES}
    results = [cohort(row, seen) for row in prior]
    stats = [score(r) for r in results]
    for s in stats:
        print(s['seed'], s['transfer'], s['progression'], s['passed'], s['pooling_lead'])
        for cue, rec in s['by_cue'].items():
            print(cue, rec['target'], {k: (v['winner'], round(v['score'],4), v['ties'])
                                       for k, v in rec['final'].items()})
    out.mkdir(parents=True, exist_ok=False)
    (out/'evidence.json').write_text(json.dumps(results, separators=(',', ':'))+'\n')
    (out/'summary.json').write_text(json.dumps(stats, indent=2)+'\n')


if __name__ == '__main__':
    arg = argparse.ArgumentParser()
    for field in ('tiles', 'balanced', 'out'):
        arg.add_argument('--'+field, type=Path, required=True)
    run(**vars(arg.parse_args()))
