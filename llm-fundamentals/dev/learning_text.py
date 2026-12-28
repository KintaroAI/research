"""F107. A fresh, balanced stream and paired spellings on held-out passages."""
import json
from pathlib import Path
import sys

import numpy as np

from flexible_text import previous
from tree_text import CASES, SWAP, WIDTH, mt, windows

SEED, FIRST = 2937, 60_000
N, HELD = 1024, 512
TOTAL = 2*N + HELD
FIXED = '783cfb740380aef9ee475f735fe93956d04ec99d8ff6af9db05616d8f9f4af68'


def check(directory, expected, names):
    manifest = (directory/'SHA256SUMS').read_bytes()
    if mt.digest(manifest) != expected:
        raise ValueError(f'Unexpected manifest in {directory}')
    records = {key: sha for sha, key in (line.split() for line in manifest.decode().splitlines())}
    for name in names:
        if mt.digest((directory/name).read_bytes()) != records['./'+name]:
            raise ValueError(f'Unexpected input {directory/name}')


def pick(candidates, seen):
    selected, starts, dropped = [], [], 0
    for source, row in candidates:
        assert len(row) == WIDTH
        other = row.translate(SWAP)
        if any(piece in seen for text in (row, other) for piece in windows(text, 48)):
            dropped += 1
            continue
        starts.append(source)
        selected.append(row)
        for text in (row, other):
            seen.update(windows(text, 48))
        if len(selected) == TOTAL:
            return selected, dict(starts=starts, rejected48=dropped)
    raise ValueError('Too few disjoint passages')


def plays(tree, meta, rng):
    book = (tree/'pg100.txt').read_text(encoding='utf-8')
    body = book.split('From fairest creatures', 1)[1].split('*** END OF THE PROJECT', 1)[0]
    text = mt.normalize('From fairest creatures'+body)
    assert mt.digest(text) == meta['S']['body']
    for pos in (WIDTH*rng.permutation(len(text)//WIDTH)).tolist():
        yield pos, text[pos:pos+WIDTH]


def stories(rng):
    records = json.loads(mt.read('data03'))
    for i in range(FIRST, len(records)):
        if records[i]['source'] != mt.TAGS['G']:
            continue
        row = mt.normalize(records[i]['story'])
        if len(row) >= WIDTH:
            pos = int(rng.integers(len(row)-WIDTH+1))
            yield [i, pos], row[pos:pos+WIDTH]


def build(tree, fixed):
    meta, old, end = previous(tree)
    check(fixed, FIXED, ['data.json', 'data.npz'])
    probes = json.loads((fixed/'data.json').read_text())
    assert max(i for src in (meta, probes) for i, _ in src['G']['starts']) < FIRST
    with np.load(fixed/'data.npz') as f:
        old['F102'] = f['test'].tobytes()
        assert f['test'][-512:].tobytes() == end
    seen = set(windows(mt.normalize(mt.read('S').decode()), 48))
    for text in old.values():
        seen.update(windows(text, 48))
    rng = np.random.default_rng(SEED)
    s, source_s = pick(plays(tree, meta, rng), seen)
    g, source_g = pick(stories(rng), seen)
    assert set(source_s['starts']).isdisjoint(meta['S']['starts'] + probes['S']['starts'])

    train, test = [], []
    for rows in (s, g):
        train.extend(rows[:N])
        train.extend(row.translate(SWAP) for row in rows[N:2*N])
        test.extend(rows[2*N:])
        test.extend(row.translate(SWAP) for row in rows[2*N:])
    perm = rng.permutation(4*N)
    a = dict(train=np.frombuffer(b''.join(train), np.uint8).reshape(-1, WIDTH)[perm],
             labels=np.repeat(np.arange(4, dtype=np.uint8), N)[perm],
             test=np.frombuffer(b''.join(test)+end, np.uint8).reshape(-1, WIDTH),
             permutation=perm)
    info = dict(seed=SEED, source=meta['source'], book=meta['book'], first=FIRST,
                S=source_s, G=source_g, cases=CASES, sizes=[HELD]*4+[256]*2,
                hashes={key:mt.digest(values.tobytes()) for key, values in a.items()})
    return a, info


def prepare(tree, fixed, out):
    a, info = build(tree, fixed)
    out.mkdir(parents=True, exist_ok=True)
    data, meta = out/'data.npz', out/'data.json'
    encoded = json.dumps(info, indent=2)+'\n'
    if data.exists() or meta.exists():
        if meta.read_text() != encoded:
            raise ValueError('Use a fresh directory')
        with np.load(data) as saved:
            for k in a:
                np.testing.assert_array_equal(a[k], saved[k], strict=True)
    else:
        np.savez(data, **a)
        meta.write_text(encoded)
    print(info['hashes'], '48-character exclusions', {k:info[k]['rejected48'] for k in 'SG'})


if __name__ == '__main__':
    prepare(*map(Path, sys.argv[1:]))
