"""C37. Change only the exploration schedule of C36."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from discover_groups import CUTS, RULES, compile_links, evaluate, execute, fit, score, transform

SOURCE = 'de9e4e8c1f2d44612289c9d8f5f6a66e8c8e9d0b71b384982a57a489fb3b0121'
PATHS = tuple(f'{i:06b}'.translate(str.maketrans('01','AB')) for i in range(64))


def explore(seed, length):
    rng = Random(3700+seed)
    return [PATHS[rng.randrange(64)] for _ in range(length)]


def replay(old):
    seed, skills, buttons = old['seed'], old['skills'], old['buttons']
    tiles = old['tiles']
    paths = explore(seed, CUTS[-1])
    trials = [[p, x] for p, (_, x) in zip(paths, old['trials'], strict=True)]
    cues = {}
    for index, cue in enumerate('uvwq'):
        target = old['cues'][cue]['target']
        width = len(target)
        key = 37000 + seed*10 + index
        sampler = Random(key)
        starts, hits = [], []
        for path, tile in trials:
            prediction = execute(skills, path+'C', tile)[-1]
            i = sampler.randrange(7-width)
            goal = transform(tile, path[:i]+target+path[i+width:]+'C', buttons)
            starts.append(i)
            hits.append(int(prediction == goal))
        shuffled = Random(key+1000).sample(hits, len(hits))
        snapshots = fit(skills, paths, hits, shuffled)
        choices = {rule: result['winner'] for rule, result in snapshots[str(CUTS[-1])].items()}
        choices.update(Constant='AB', Given=target)
        tests = {rule: evaluate(skills, tiles, winner) for rule, winner in choices.items()}
        cues[cue] = dict(target=target, starts=starts, hits=hits, shuffled=shuffled,
                         snapshots=snapshots, tests=tests)
    return dict(seed=seed, skills=skills, buttons=buttons, trials=trials, tiles=tiles, cues=cues)


def stats(row):
    report = score(row)
    report.update(effects={}, literal={}, coverage={})
    for cut in CUTS:
        n = str(cut)
        named = Counter()
        effects = Counter()
        cells = {}
        paths = [p for p, _ in row['trials'][:cut]]
        counts = Counter(paths)
        for cue, trial in row['cues'].items():
            cells[cue] = len(set(zip(paths, trial['starts'][:cut], strict=True)))
            for rule in RULES:
                wanted = trial['target']
                got = trial['snapshots'][n][rule]['winner']
                named[rule] += int(got == wanted)
                effects[rule] += int(compile_links(row['skills'], got) ==
                                     compile_links(row['skills'], wanted))
        report['effects'][n], report['literal'][n] = effects, named
        report['coverage'][n] = dict(paths=len(counts), least=min(counts[p] for p in PATHS),
                                      most=max(counts.values()), cells=cells)
    report['early_lead'] = all(report['progression'][n]['Pooled'] >
                               report['progression'][n]['Separate'] for n in ('256','640'))
    return report


def run(source, out):
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    raw = (source/'evidence.json').read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError('Use original C36 archive')
    before = json.loads(raw)
    assert [r['seed'] for r in before] == [0, 1]
    rows = [replay(row) for row in before]
    assert json.loads(raw) == before
    summary = [stats(r) for r in rows]
    for item in summary:
        for key in ('seed', 'passed', 'early_lead', 'pooling_lead', 'transfer',
                    'progression', 'effects', 'literal', 'coverage'):
            print(key, item[key])
    out.mkdir(parents=True, exist_ok=False)
    (out/'evidence.json').write_text(json.dumps(rows, separators=(',', ':'))+'\n')
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    files = ['evidence.json', 'summary.json']
    (out/'SHA256SUMS').write_text(''.join(
        f'{sha256((out/name).read_bytes()).hexdigest()}  {name}\n' for name in files))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for k in ('source', 'out'):
        parser.add_argument('--'+k, type=Path, required=True)
    run(**vars(parser.parse_args()))
