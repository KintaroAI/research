"""F102. Fresh paired spelling probes and unchanged F64 retention passages."""
import argparse
import json
from pathlib import Path

import numpy as np

from tree_text import BOOK, CASES, SWAP, WIDTH, ex, mt, windows

SEED = 2925
FIRST = 55_000
N = 512
F101 = {
    'pg100.txt': BOOK,
    'data.json': 'ad5075d1a36a896e10c0f8c6780be0ac28162e297efb2df24563c9eb9adde335',
    'data.npz': '6ac2d13285bd3814a2e7943de25c4c0ca96f9c7513e83477a7dbf7aa129dfe9e',
}


def previous(source):
    for name, digest in F101.items():
        if mt.digest((source / name).read_bytes()) != digest:
            raise ValueError(f'Unexpected F101 input {name}')
    meta = json.loads((source / 'data.json').read_text())
    with np.load(source / 'data.npz') as f:
        train, test, labels = f['train'], f['test'], f['labels']
    # Include both the original, pre-exchange windows and their actual presentation.
    old = dict(stream=train.tobytes(), tests=test.tobytes())
    for i, k in enumerate('SG'):
        original = train[labels == 2*i].tobytes()
        swapped = train[labels == 2*i+1].tobytes()
        old['base'+k] = original + swapped.translate(SWAP) + test[512*i:512*i+256].tobytes()
        assert mt.digest(test[1024+256*i:1280+256*i].tobytes()) == ex.CHECK['end-'+k]
    # F64 used both the early training segments and the subsequent visits.
    first, probes, info = mt.corpora()
    assert info['raw'] == meta['source']
    for k in 'SG':
        old['train'+k], old['probe'+k] = first[k], probes[k]
    raw = mt.read('S')
    old['visitS'] = mt.normalize(raw[:9*len(raw)//10].decode())[mt.TRAIN:mt.TRAIN+ex.ROWS*WIDTH]
    old['visitG'] = mt.stories('data03', 5000)['G'][:ex.ROWS*WIDTH]
    for k in 'SG':
        assert mt.digest(old['visit'+k]) == ex.CHECK[k]
    return meta, old, test[1024:].tobytes()


def shakespeare(source, meta, old, rng):
    book = (source / 'pg100.txt').read_text(encoding='utf-8')
    body = book.split('From fairest creatures', 1)[1].split('*** END OF THE PROJECT', 1)[0]
    text = mt.normalize('From fairest creatures' + body)
    assert mt.digest(text) == meta['S']['body']
    seen = set(windows(mt.normalize(mt.read('S').decode()), 48))
    for key, blob in old.items():
        if key.endswith('S') or key in ('stream', 'tests'):
            seen.update(windows(blob, 48))
    starts, rows, rejected = [], [], 0
    for index in rng.permutation(len(text) // WIDTH).tolist():
        pos = WIDTH * index
        row = text[pos:pos+WIDTH]
        if any(piece in seen for piece in windows(row, 48)):
            rejected += 1
            continue
        starts.append(pos)
        rows.append(row)
        seen.update(windows(row, 48))
        if len(rows) == N:
            break
    assert len(rows) == N and set(starts).isdisjoint(meta['S']['starts'])
    return b''.join(rows), dict(body=mt.digest(text), starts=starts, rejected48=rejected)


def stories(meta, rng):
    assert max(i for i, _ in meta['G']['starts']) < FIRST
    records = json.loads(mt.read('data03'))
    starts, rows = [], []
    for i in range(FIRST, len(records)):
        if records[i]['source'] != mt.TAGS['G']:
            continue
        text = mt.normalize(records[i]['story'])
        if len(text) < WIDTH:
            continue
        pos = int(rng.integers(len(text)-WIDTH+1))
        starts.append([i, pos])
        rows.append(text[pos:pos+WIDTH])
        if len(rows) == N:
            break
    assert len(rows) == N
    return b''.join(rows), dict(first=FIRST, starts=starts)


def prepare(source):
    meta, old, end = previous(source)
    rng = np.random.default_rng(SEED)
    s, s_info = shakespeare(source, meta, old, rng)
    g, g_info = stories(meta, rng)
    # Both versions of each base passage are intentionally present at test time.
    ex.verify('F102 plain', s + g, old)
    ex.verify('F102 swapped', (s + g).translate(SWAP), old)
    fresh = s + s.translate(SWAP) + g + g.translate(SWAP)
    ex.verify('F102 fresh', fresh, old)
    test = np.frombuffer(fresh + end, np.uint8).reshape(-1, WIDTH)
    assert test.shape == (2560, 129)
    info = dict(hash=mt.digest(test.tobytes()), seed=SEED, f101=F101, source=meta['source'],
                S=s_info, G=g_info, cases=CASES, sizes=[N]*4 + [ex.TEST]*2)
    return test, info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    test, info = prepare(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    arrays, description = args.out / 'data.npz', args.out / 'data.json'
    encoded = json.dumps(info, indent=2) + '\n'
    if arrays.exists() or description.exists():
        if description.read_text() != encoded:
            raise ValueError('Refusing to replace different F102 probes')
        with np.load(arrays) as saved:
            np.testing.assert_array_equal(saved['test'], test, strict=True)
    else:
        np.savez(arrays, test=test)
        description.write_text(encoded)
    print('F102 test', test.shape, info['hash'], 'S exclusions', info['S']['rejected48'])
