"""C41. Move the five interior cuts together. Reuse the checked C40 controls."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import pairwise, product
import json
from math import isclose, sqrt
from pathlib import Path
from random import Random

from group_boundaries import alignment, assess, compile_links, cuts, expand, fit, test_group

ARCHIVE = {
    'evidence.json': '1aac213782a13502f1c8a3373282f75c88ce0bf80726bf90fe9b9ccc6c9bbcc4',
    'summary.json': '1e877c81894cce4e239dc4090754c02fdf3dfa757eb42cd6e01c705e3854a468',
}


def vocabulary(pieces):
    words = (''.join(p) for p in product('AB', repeat=4))
    codes = dict(zip('0123456789mnoprs', words, strict=True))
    table = {**pieces, 'A': 'A', 'B': 'B', **codes}
    assert len(set(table.values())) == len(table) == 30
    return table


def shift(path, pieces, direction):
    """Leave both outer edges fixed, including when all pieces have equal lengths."""
    if direction not in (-1, 1):
        raise ValueError('Expected one step left or right')
    codes = {word:k for k, word in pieces.items()}
    raw = expand(path, pieces)
    old = cuts(path, pieces)
    new = [0, *(i + direction for i in old[1:-1]), len(raw)]
    assert len(old) == 7 and set(old).intersection(new) == {0, len(raw)}
    result = ''.join(codes[raw[i:j]] for i, j in pairwise(new))
    assert len(result) == 6 and cuts(result, pieces) == new
    assert expand(result, pieces) == raw
    return result


def present(paths, pieces, seed):
    rng = Random(4100 + seed)
    directions = [rng.choice((-1, 1)) for _ in paths]
    return [shift(p, pieces, d) for p, d in zip(paths, directions, strict=True)], directions


def replay(row):
    """Append one new arm. No other choices or probe answers enter the scorer."""
    pieces = vocabulary(row['expansions'])
    paths, directions = present([p for p, _ in row['trials']], pieces, row['seed'])
    links = row['skills'].copy()
    for key, steps in pieces.items():
        grid = list(compile_links(links, steps))
        assert key not in links or grid == links[key]
        links[key] = grid
    maps = {k: links[k] for k in pieces}
    frozen = json.dumps(links)
    # Finish all selections before looking at any transfer tests.
    stages = {key: fit(maps, paths, cue['hits']) for key, cue in row['cues'].items()}
    cues = {}
    for key, c in row['cues'].items():
        snaps = {n: dict(old, Shifted=stages[key][n]) for n, old in c['snapshots'].items()}
        winner = snaps['1280']['Shifted']['winner']
        tests = dict(c['tests'], Shifted=test_group(links, row['tiles'], winner))
        cues[key] = dict(c, snapshots=snaps, tests=tests)
    assert json.dumps(links) == frozen
    return dict(row, shifted=paths, directions=directions, skills=links, expansions=pieces, cues=cues)


def correlation(counts, bits):
    n, x, y = len(counts), sum(counts), sum(bits)
    xy = sum(v*h for v,h in zip(counts, bits, strict=True))
    norm = sqrt((n*sum(v*v for v in counts) - x*x) * y * (n-y))
    return (n*xy - x*y) / norm if norm else 0.


def diagnose(row):
    """Score the intended effect after selection. Geometry can agree despite shifted offsets."""
    paths, links = row['shifted'], row['skills']
    pieces = row['expansions']
    report = dict(left=row['directions'].count(-1), right=row['directions'].count(1),
                  first=Counter(len(pieces[s[0]]) for s in paths),
                  last=Counter(len(pieces[s[-1]]) for s in paths), cues={})
    for name, c in row['cues'].items():
        desired = compile_links(links, c['target'])
        width = c['width']
        counts = []
        same = [0, 0]
        for p, start, bit in zip(paths, c['starts'], c['hits'], strict=True):
            matches = [compile_links(links, p[i:i+width]) == desired for i in range(7-width)]
            counts.append(sum(matches))
            same[bit] += matches[start]
        target_r = correlation(counts, c['hits'])
        final = c['snapshots']['1280']['Shifted']
        winner = final['winner']
        assert target_r <= final['score'] + 1e-12 or not sum(counts)
        if len(winner) == width and compile_links(links, winner) == desired:
            assert isclose(final['score'], target_r, abs_tol=1e-12)
        report['cues'][name] = dict(same_on_hits=same[1], same_on_misses=same[0],
                                    hits=sum(c['hits']), target_r=target_r)
    return report


def score(row, control):
    stats = assess(row, {'Shifted': row['shifted']})
    # Removing the new arm must reproduce the exact C40 report, including its costs.
    old = json.loads(json.dumps(stats),
                     object_hook=lambda d: {k:v for k,v in d.items() if k != 'Shifted'})
    assert old == control
    overlap = alignment(row, 'shifted')
    assert overlap['lost'] == len(row['trials']) * 5
    assert overlap['spans']['both'] == overlap['successes']['both'] == 0
    stats.update(shift_alignment=overlap, diagnostics=diagnose(row))
    return stats


def read(source, name):
    raw = (source/name).read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE[name]:
        raise ValueError('Expected the archived C40 '+name)
    return json.loads(raw)


def run(source, out):
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    originals, controls = read(source, 'evidence.json'), read(source, 'summary.json')
    rows = [replay(old) for old in originals]
    assert originals == read(source, 'evidence.json')
    summary = [score(row, control) for row, control in zip(rows, controls, strict=True)]
    for item in summary:
        for key in ('seed','transfer','half','progression','identified'):
            print(key, item[key])
        print('alignment', {k:v for k,v in item['shift_alignment'].items() if k != 'cues'})
        print('lengths', {k:v for k,v in item['diagnostics'].items() if k != 'cues'})
        print('tokens', item['inventory']['Shifted'])
        for k, cue in item['cues'].items():
            print(k, cue['target'], cue['width'], cue['final']['Shifted'],
                  item['diagnostics']['cues'][k])
    for key in ('transfer', 'half'):
        for other in ('Aligned', 'Recut', 'Flat'):
            leads = [r[key][other] - r[key]['Shifted'] for r in summary]
            print(key, other, 'minus Shifted', leads)
    out.mkdir(parents=True, exist_ok=False)
    (out/'evidence.json').write_text(json.dumps(rows, separators=(',', ':'))+'\n')
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    (out/'SHA256SUMS').write_text(''.join(
        f'{sha256((out/k).read_bytes()).hexdigest()}  {k}\n' for k in ARCHIVE))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('source', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
