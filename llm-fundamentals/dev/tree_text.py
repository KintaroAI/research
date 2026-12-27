"""F101. Prepare the common stream and paired spelling probes before training."""
import argparse
import json
from pathlib import Path

import numpy as np

import fresh_excerpts as ex
from fresh_excerpts import mt, WIDTH

BOOK = 'eb61e33cab23dbe712ad57091ded6c7292ba91ac3bb2764f51a3223ec0068fe5'
URL = 'https://www.gutenberg.org/cache/epub/100/pg100.txt'
SEED = 2922
FIRST = 50_000
N, HELD = 1024, 256
TOTAL = 2*N + HELD
SWAP = bytes.maketrans(b'io', b'oi')
CASES = ('S', 'Sio', 'G', 'Gio', 'end-S', 'end-G')


def windows(text, width):
    return (text[i:i+width] for i in range(len(text)-width+1))


def shakespeare(book, old, rng):
    # Keep the text from the first sonnet through the last work, without the catalogue.
    body = book.decode().split('From fairest creatures', 1)[1].split('*** END OF THE PROJECT', 1)[0]
    text = mt.normalize('From fairest creatures' + body)
    seen = set(windows(mt.normalize(mt.read('S').decode()), 48))
    for key, raw in old.items():
        if key.endswith('S'):
            seen.update(windows(raw, 48))
    starts, selected, dropped = [], [], 0
    for i in rng.permutation(len(text)//WIDTH).tolist():
        pos = i*WIDTH
        row = text[pos:pos+WIDTH]
        if any(part in seen for part in windows(row, 48)):
            dropped += 1
            continue
        seen.update(windows(row, 48))
        starts.append(pos)
        selected.append(row)
        if len(selected) == TOTAL:
            break
    assert len(selected) == TOTAL
    return selected, dict(body=mt.digest(text), starts=starts, rejected48=dropped)


def stories(shard, rng):
    starts, selected = [], []
    for i in range(FIRST, len(shard)):
        record = shard[i]
        if record['source'] != mt.TAGS['G']:
            continue
        text = mt.normalize(record['story'])
        if len(text) < WIDTH:
            continue
        pos = int(rng.integers(len(text)-WIDTH+1))
        starts.append([i, pos])
        selected.append(text[pos:pos+WIDTH])
        if len(selected) == TOTAL:
            break
    assert len(selected) == TOTAL
    order = rng.permutation(TOTAL)
    return [selected[i] for i in order], dict(first=FIRST, starts=[starts[i] for i in order])


def prepare(book):
    if mt.digest(book) != BOOK:
        raise ValueError('Expected the 17 October 2026 edition of Gutenberg 100')
    train, probe, source = mt.corpora()
    old = {name+k: v for name, part in [('train', train), ('probe', probe)]
           for k, v in part.items() if k in 'SG'}
    raw = mt.read('S')
    rest = mt.normalize(raw[:9*len(raw)//10].decode())[mt.TRAIN:]
    visits = dict(S=rest[:WIDTH*N], G=mt.stories('data03', 5000)['G'][:WIDTH*N],
                  **{'end-S': rest[WIDTH*1040:WIDTH*1296],
                     'end-G': mt.stories('data03', 10000)['G'][:WIDTH*HELD]})
    assert {k: mt.digest(v) for k, v in visits.items()} == ex.CHECK
    old.update(visits)
    rng = np.random.default_rng(SEED)
    s, s_info = shakespeare(book, old, rng)
    g, g_info = stories(json.loads(mt.read('data03')), rng)

    # Check whole 128-character matches at arbitrary offsets with both spellings.
    # The two spellings of each new test are intentional paired observations.
    base = b''.join(s+g)
    ex.verify('new windows', base, old)
    ex.verify('new windows swapped', base.translate(SWAP), old)
    training, tests = [], []
    for rows in (s, g):
        training.extend(rows[:N])
        training.extend(x.translate(SWAP) for x in rows[N:2*N])
        tests.extend(rows[2*N:])
        tests.extend(x.translate(SWAP) for x in rows[2*N:])
    ex.verify('actual stream', b''.join(training), {**old, 'paired': b''.join(tests)})
    perm = np.random.default_rng(SEED).permutation(4*N)
    arrays = dict(
        train=np.frombuffer(b''.join(training), np.uint8).reshape(-1, WIDTH)[perm],
        labels=np.repeat(np.arange(4, dtype=np.uint8), N)[perm],
        test=np.frombuffer(b''.join(tests)+old['end-S']+old['end-G'], np.uint8).reshape(-1, WIDTH))
    assert arrays['test'].shape == (6*HELD, WIDTH)
    info = dict(seed=SEED, source=source['raw'], book=BOOK, url=URL, S=s_info, G=g_info,
                old=ex.CHECK, cases=CASES, train_per_case=N, test_per_case=HELD,
                hashes={k: mt.digest(v.tobytes()) for k, v in arrays.items()})
    return arrays, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--book', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    arrays, info = prepare(args.book.read_bytes())
    args.out.mkdir(exist_ok=True, parents=True)
    data, meta = args.out/'data.npz', args.out/'data.json'
    description = json.dumps(info, indent=2)+'\n'
    if data.exists() or meta.exists():
        if meta.read_text() != description:
            raise ValueError('Refusing to replace a different data set')
        with np.load(data) as saved:
            for k, x in arrays.items():
                np.testing.assert_array_equal(x, saved[k], strict=True)
    else:
        np.savez(data, **arrays)
        meta.write_text(description)
    print('F101 inputs', info['hashes'], 'S exclusions', info['S']['rejected48'])


if __name__ == '__main__':
    main()
