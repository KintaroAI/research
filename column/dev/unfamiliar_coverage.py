"""Post hoc C96. Does the observed input variation explain every missed opportunity?"""
import argparse
import json
from math import prod
from pathlib import Path
from statistics import median


def when_ready(rows):
    # Identify a row with its complement. This leaves three independent bits.
    # Four different points in that space span it unless they form a plane.
    points = set()
    for t, x in enumerate(rows, 1):
        x ^= rows[0]
        points.add(min(x, 15-x))
        if len(points) == 4:
            a, b, c, d = points
            if a ^ b ^ c ^ d == 0:
                continue
        if len(points) >= 4:
            return t
    return None


def third_change(rows):
    seen = set()
    for t, (a, b) in enumerate(zip(rows, rows[1:]), 2):
        if a != b:
            assert (a ^ b).bit_count() == 1
            seen.add(a ^ b)
        if len(seen) == 3:
            return t
    return None


def audit(layouts, name):
    first = []
    for layout in layouts.values():
        for episode in layout['episodes']:
            if episode['kind'] != name:
                continue
            for start, table, record in zip(layout['starts'], layout['tables'], episode['records'], strict=True):
                if table['cross'] == '-':
                    assert all(x is None for x in record['picks']) and record['first'] is None
                    continue
                rows = [int(''.join(x[j] for j in start['support']), 2) for x in episode['scenes']]
                ready = when_ready(rows)
                if name == 'Walk':
                    assert ready == third_change(rows)
                assert ready == record['first']
                assert [(k is not None) for k in record['picks']] == [
                    ready is not None and k >= ready for k in (4, 8, 16, 32, 64, 128)]
                first.append(ready if ready else 129)
    return first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    scores, evidence = (json.loads((root/(name+'.json')).read_text()) for name in ('summary', 'evidence'))
    for name in ('Independent', 'Walk'):
        first = audit(evidence, name)
        print(name, 'eligible', len(first), 'median', median(first), 'maximum', max(first), 'censored', first.count(129))
        for n in [4, 8, 16, 32, 64, 128]:
            x = scores[name][str(n)]
            m, total, t = x['methods'], x['denominator'], n-1
            p = (prod(1-k/2**t for k in (1, 2, 4)) if name == 'Independent'
                 else 1-6*(22/24)**t+8*(21/24)**t-3*(20/24)**t)
            print(n, x['counts']['active'], round(len(first)*p, 2),
                  *[f'{100*m[k]["held"]/total:.4f}' for k in ('Select', 'Matched', 'Always', 'Novel', 'Cross')],
                  x['passed'])
            if n == 32:
                for k, z in m.items():
                    print(k, 'missing', round(100*z['missing']/(36*16*35*8*12870*8), 5),
                          'live', round(100*z['live']/total, 5),
                          {key: v//36 for key, v in z.items()} if k == 'Novel' else '')
                print('gains', [round(600*(v['Matched']-v['Novel'])/total, 3) for v in x['layouts'].values()])


if __name__ == '__main__':
    main()
