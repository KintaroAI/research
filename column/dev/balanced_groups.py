"""C35. Cross candidate order with cue meaning on frozen C33 skills."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from frozen_tiles import Stream, execute, transform

SOURCE = 'ce169e05f162d1077c8b4136dd0372bc3d1a8998e13a0aea43cb266ade600b9c'
CUES = 'uv'
PAIRS = ('AB', 'BA')
CONTEXTS = ('gC', 'gAC', 'BgC')
RULES = ('learned', 'first', 'constant', 'fixed', 'reversed')


def original_tiles(data):
    for group in data['demos'].values():
        yield from group
    yield from data['check']
    for part in ('base', 'extended'):
        yield from data[part]['tiles']
        for _, tile, _ in data[part]['lessons']:
            yield tile


def open_source(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Pass the original C33 evidence.json")
    return json.loads(raw)


def prepare(data, seen):
    # Advance a fresh RNG, excluding the whole C33 archive for both seeds.
    stream = Stream(3500 + data['seed'])
    stream.seen = seen
    marks = list(product(CUES, range(36)))
    stream.rng.shuffle(marks)
    lessons = [[cue, stream.tile(mark)] for cue, mark in marks for _ in range(2)]
    return dict(seed=data['seed'], skills=data['skills'], choice=data['base']['choice'],
                cipher=data['cipher'], buttons=data['buttons'], lessons=lessons,
                tiles=stream.probes())


def bind(order, scores):
    result = {r: {} for r in RULES}
    for cue, fixed in zip(CUES, PAIRS):
        a, b = scores[cue]
        result['learned'][cue] = order[int(b > a)]
        result['first'][cue] = order[0]
        result['constant'][cue] = 'AB'
        result['fixed'][cue] = fixed
        result['reversed'][cue] = order[int(a > b)]
    return result


def train(data, order, expected):
    # Only the simulator knows the cue assignment. Each probe executes one group.
    scores = {k: [0, 0] for k in CUES}
    history = []
    for i, (cue, tile) in enumerate(data['lessons']):
        k = i % 2
        reader = dict(zip('xyz', data['choice']))[data['cipher'][2]]
        guess = execute(data['skills'], order[k] + reader, tile)[-1]
        reward = int(guess == transform(tile, expected[cue] + 'C', data['buttons']))
        scores[cue][k] += reward
        history.append([guess, reward])
    return scores, history


def expand(code, binding, query):
    lookup = dict(zip('xyz', code))
    lookup.update(binding)
    return [lookup[t] for t in query]


def evaluate(data, bindings, context, cue, target_group):
    skills, layouts, buttons = data['skills'], data['tiles'], data['buttons']
    query = context.translate(str.maketrans('ABCg', data['cipher'] + cue))
    target_path = context.replace('g', target_group)
    paths = {r: expand(data['choice'], b, query) for r, b in bindings.items()}
    calls = {len(''.join(p)) for p in paths.values()}
    assert calls == {len(target_path)}
    counts = Counter()
    examples = []
    for tile, donor in zip(layouts, layouts[1:] + layouts[:1]):
        goal = transform(tile, target_path, buttons)
        counterfactual = transform(donor, target_path, buttons)
        assert goal != counterfactual
        predictions = {}
        for rule, steps in paths.items():
            trace = execute(skills, ''.join(steps), tile)
            predictions[rule] = trace[-1]
            counts[rule] += int(trace[-1] == goal)
            if rule == 'learned':
                board = trace[-2]
                counts['board'] += int(board == transform(tile, target_path[:-1], buttons))
                replacement = execute(skills, steps[0], donor)[-1]
                swapped = execute(skills, ''.join(steps[1:]), replacement)[-1]
                counts['donor'] += int(swapped == counterfactual)
                counts['original'] += int(swapped == goal)
        examples.append([goal, board, swapped, *predictions.values()])
    return dict(query=query, paths=paths, calls=len(target_path), scores=dict(counts),
                answers=examples)


def cell(data, order, meaning):
    expected = dict(zip(CUES, meaning))
    scores, history = train(data, order, expected)
    bindings = bind(order, scores)
    results = {}
    for context, cue in product(CONTEXTS, CUES):
        results[context.replace('g', cue)] = evaluate(
            data, bindings, context, cue, expected[cue])
    # Only the scorer can compare both cue variants after predictions have stopped.
    for rows in zip(*(r['answers'] for r in results.values())):
        assert len({x[0] for x in rows}) == 6, "Ambiguous readout"
    return dict(order=order, meaning=expected, wins=scores, history=history,
                bindings=bindings, tests=results)


def report(data):
    answer = []
    for d in data:
        cells = []
        totals = {name: Counter() for name in CONTEXTS}
        for case in d['cells']:
            trials = {r: t['scores'] for r, t in case['tests'].items()}
            for route, scores in trials.items():
                totals[route.translate(str.maketrans('uv', 'gg'))].update(scores)
            unique = all(a != b for a, b in case['wins'].values())
            bound = case['bindings']['learned'] == case['meaning']
            exact = all(all(s[k] == len(d['tiles']) for k in ('learned', 'board', 'donor'))
                        and s['original'] == 0 for s in trials.values())
            cells.append(dict(order=case['order'], meaning=case['meaning'],
                              wins=case['wins'], scores=trials, passed=unique and bound and exact))
        lead = all(t['learned'] > max(t[k] for k in RULES[1:]) for t in totals.values())
        answer.append(dict(seed=d['seed'], cells=cells, totals=totals, lead=lead,
                           passed=lead and all(c['passed'] for c in cells)))
    return answer


def run(source):
    seen = {transform(x, path, ()) for old in source for x in original_tiles(old)
            for path in ('', 'A', 'AA', 'AAA', 'B', 'AB', 'AAB', 'AAAB')}
    rows = [prepare(old, seen) for old in source]
    for row in rows:
        state = json.dumps(row['skills'])
        row['cells'] = [cell(row, order, meaning)
                        for order, meaning in product((PAIRS, PAIRS[::-1]), repeat=2)]
        assert json.dumps(row['skills']) == state
    return rows


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument('--base', type=Path, required=True)
    arg.add_argument('--out', type=Path, required=True)
    cfg = arg.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=True)
    if any(cfg.out.iterdir()):
        arg.error('Choose an empty output directory')
    data = run(open_source(cfg.base))
    summary = report(data)
    from balanced_groups_view import render
    files = {'evidence.json': json.dumps(data, separators=(',', ':')),
             'summary.json': json.dumps(summary, indent=2), 'comparison.html': render(data)}
    hashes = []
    for key, payload in files.items():
        raw = (payload + '\n').encode()
        (cfg.out / key).write_bytes(raw)
        hashes.append(sha256(raw).hexdigest() + '  ' + key)
    (cfg.out / 'SHA256SUMS').write_text('\n'.join(hashes) + '\n')
    for row in summary:
        print(row['seed'], row['passed'], row['totals'])


if __name__ == '__main__':
    main()
