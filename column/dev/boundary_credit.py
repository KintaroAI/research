"""C40 post hoc diagnostic. Split the observed Recut correlation without refitting."""
from itertools import accumulate
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import mean
import sys

from verify_discover_groups import effect


def split_score(xs, ys, kept):
    """Each trial contributes (x-mean(x))*(y-mean(y)) with a common denominator."""
    n, x, y = len(xs), sum(xs), sum(ys)
    scale = n * sqrt((n*sum(v*v for v in xs)-x*x) * y * (n-y))
    sums = [0, 0]
    for v, bit, ok in zip(xs, ys, kept, strict=True):
        sums[int(ok)] += (n*v-x) * (n*bit-y)
    return sums[1] / scale, sums[0] / scale


def contributions(row, cue):
    pieces = row['expansions']
    final = cue['snapshots']['1280']['Recut']
    winner = final['winner']
    size = len(winner)
    target = effect(''.join(pieces[k] for k in winner))
    xs, kept = [], []
    for (path, _), recut, start in zip(row['trials'], row['recut'], cue['starts'], strict=True):
        raw = ''.join(pieces[c] for c in recut)
        a, b = [list(accumulate((len(pieces[k]) for k in p), initial=0)) for p in (path, recut)]
        spans = list(zip(b, b[size:]))
        xs.append(sum(effect(raw[i:j]) == target for i, j in spans))
        kept.append((a[start], a[start+cue['width']]) in spans)
    same, other = split_score(xs, cue['hits'], kept)
    assert isclose(same+other, final['score'], abs_tol=1e-12)
    return same, other


def diagnose(out):
    rows = json.loads((out/'evidence.json').read_bytes())
    all_parts = []
    print('Seed cue target width / same endpoints and count / other / total Pearson r')
    for row in rows:
        for name, c in row['cues'].items():
            parts = contributions(row, c)
            all_parts.append(parts)
            print(row['seed'], name, c['target'], c['width'],
                  *(f'{v:.6f}' for v in (*parts, sum(parts))))
    average = [mean(z) for z in zip(*all_parts, strict=True)]
    print('Mean by cue and seed', *average, sum(average))


if __name__ == '__main__':
    diagnose(Path(sys.argv[1]))
