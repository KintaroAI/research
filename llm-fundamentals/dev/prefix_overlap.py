"""F163 descriptive split of archived name pairs by overlap with bytes 0–3.

Use python3 -B prefix_overlap.py OUT F158 for the published archives.
For an independent reproduction supply --verified-sha256 with the digest of
the newly audited F163 verified.json. Timing fields vary between executions.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path


VERIFIED = '1bf3bd04c9b711e74ef42a150f823e0abf0afd40b311465eb40936bc72d8b891'
ARMS = ('Full', 'Capitals', 'Prefix', 'PrefixRandom')
SEEDS = ('Dense-1461', 'Dense-1462')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, digest):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, f'Archive digest mismatch for {path}')
    return json.loads(raw)


def archive(folder, digest):
    verified = read(folder/'verified.json', digest)
    setup = read(folder/'setup.json', verified['setup'])
    scores = read(folder/'scores.json', verified['scores_sha'])
    require(scores['setup'] == verified['setup'], 'Scores refer to a different setup')
    return verified, setup, scores['fits']


def both(pair):
    require(len(pair) == 2 and all(len(row) == 2 for row in pair), 'Expected two contexts and candidates')
    require(all(math.isfinite(x) for row in pair for x in row), 'Nonfinite candidate score')
    return pair[0][0] > pair[0][1] and pair[1][1] > pair[1][0]


def split(out, prior, digest=VERIFIED):
    checked, setup, fits = archive(out, digest)
    old, source, original = archive(prior, checked['names'])
    require(setup['names'] == checked['names'] and not old['failed'], 'Unverified F158 cases')
    require(setup['inputs'] == checked['inputs'] == source['inputs'], 'Different name inputs')
    rows = source['rows']
    require(rows == old['rows'] and len(rows) == len({r['doc'] for r in rows}) == 512,
            'Different paired stories')
    require(old['groups'] == checked['groups'] and old['groups'][2:] == ['256–511', '640+'],
            'Unexpected gap groups')
    overlaps = []
    for i, row in enumerate(rows):
        sizes = {len(name.encode()) for name in row['pair']}
        start = row['first']
        require(len(sizes) == 1 and start >= 0 and row['group'] == i//128, 'Invalid name offsets')
        end = start + sizes.pop()
        require(end + row['gap'] == row['target'], 'Invalid gap')
        if start < 4:
            require(start == 0 and end <= 4, 'Unexpected partial overlap')
        overlaps.append(start < 4)

    lines = []
    for g, expected in ((2, 32), (3, 63)):
        group = slice(g*128, (g+1)*128)
        inside = overlaps[group]
        require(sum(inside) == expected, 'Unexpected overlap count')
        for label in SEEDS:
            require(setup['weights'][label] == checked['weights'][label] ==
                    original[label]['checkpoint'] == old['fits'][label]['checkpoint'],
                    'Different Dense checkpoint')
            cells = [[], []]
            for arm in ARMS:
                record = fits[label][arm]
                require(len(record['scores']) == 512, 'Incomplete candidate scores')
                wins = [both(p) for p in record['scores'][group]]
                counts = [sum(w and hit == side for w, hit in zip(wins, inside))
                          for side in (True, False)]
                totals = checked['fits'][label][arm]['stats'][g]
                require(totals['n'] == record['stats'][g]['n'] == 128 and
                        sum(counts) == totals['both'] == record['stats'][g]['both'] ==
                        checked['pairs'][label][g]['counts'][arm], 'Split does not match archived count')
                if arm == 'Full':
                    require(sum(counts) == setup['full'][label][g] and
                            wins == [both(p) for p in original[label]['scores'][group]],
                            'Different F158 Full outcomes')
                for side, count in zip(cells, counts):
                    side.append(str(count))
            for subgroup, results in zip((f'At zero ({expected})', f'Later ({128-expected})'), cells):
                lines.append('| ' + ' | '.join([checked['groups'][g], label[-4:], subgroup, *results]) + ' |')
    return '\n'.join([
        '### Did the earlier name overlap the reserved bytes?',
        '',
        'This exploratory split was added after inspecting the open stories.',
        'Every overlapping name started at byte zero and fit entirely in bytes 0–3.',
        'Both Prefix and PrefixRandom therefore kept the complete name in those cases.',
        'Cells count stories with both variants correct. Parentheses give the group size.',
        'The registered comparison uses all 128 stories per gap.',
        '',
        '| Gap | Seed | Earlier name | Full | Capitals | Prefix | PrefixRandom |',
        '|---|---:|---|---:|---:|---:|---:|',
        *lines,
    ])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', metavar='OUT', type=Path)
    parser.add_argument('prior', metavar='F158', type=Path)
    parser.add_argument('--verified-sha256', default=VERIFIED)
    args = parser.parse_args()
    print(split(args.out, args.prior, args.verified_sha256))
