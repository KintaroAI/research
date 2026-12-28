"""F139. Matched, disjoint ordinary and rare-return streams for the twelve F135 pairs."""
import json
from pathlib import Path
import sys

import numpy as np

from absence_text import accept
from flexible_text import F101
from learning_text import plays
from quiet_stories import F128, SHARDS
from tree_text import mt, windows, WIDTH

F133 = 'f77ac015bb685f93c4758b6fd0c7b0b00d84fb92ea4941b426b4790ff94273a3'
TRIALS, DRAWS = 12, 8
EPISODES = TRIALS * DRAWS
START, BLOCKS, BLOCK = 64, 8, 32
N = START + BLOCKS * BLOCK
STORIES, PLAYS, SCHEDULE = 1392701, 1392702, 1392800
STORY_SHARDS = {k: SHARDS[k] for k in (16, 17)}


def reserve(used, batch):
    """Only within-passage spans count. The reader sees no cross-passage context."""
    assert batch.dtype == np.uint8 and batch.ndim == 2 and batch.shape[1] == WIDTH
    for row in batch:
        used.update(windows(row.tobytes(), 48))


def history(prior, pairs):
    """F135 used F128's opening and F133's Gradual streams. Check their coverage."""
    assert mt.digest((prior/'data.json').read_bytes()) == F128
    assert mt.digest((pairs/'data.json').read_bytes()) == F133
    pins = json.loads((prior/'data.json').read_text())['sha256']
    seen = set()
    with np.load(prior/'data.npz') as data:
        assert {k: mt.digest(data[k].tobytes()) for k in data} == pins
        for key in ('pretrain', 'tests', 'Fresh', 'Control'):
            reserve(seen, data[key])
        play_rows = data['Fresh'][4068:4068+8192][data['fresh_labels'][:8192]]
        original = sorted(map(bytes, play_rows))
        assert len(original) == 2048
    pins = json.loads((pairs/'data.json').read_text())['hashes']
    for trial in range(TRIALS):
        a, b = f'{trial:02}-Plain', f'{trial:02}-Gradual'
        plain = np.load(pairs/(a+'.npy'))
        mixed = np.load(pairs/(b+'.npy'))
        assert plain.shape == mixed.shape == (16384, WIDTH)
        assert mt.digest(plain.tobytes()) == pins[a] and mt.digest(mixed.tobytes()) == pins[b]
        assert sorted(map(bytes, mixed[np.any(mixed != plain, axis=1)])) == original
        reserve(seen, plain)
    return seen


def excerpts(shard, records, rng):
    for i, record in enumerate(records):
        if record['source'] != mt.TAGS['H']:
            continue
        text = mt.normalize(record['story'])
        if len(text) >= WIDTH:
            offset = int(rng.integers(len(text) - WIDTH + 1))
            yield (shard, i, offset), text[offset:offset+WIDTH]


def stories(rng, shards=STORY_SHARDS):
    base = mt.FILES['data03'][0].parent
    for shard, pin in shards.items():
        blob = (base/f'data{shard}.json').read_bytes()
        assert mt.digest(blob) == pin
        yield from excerpts(shard, json.loads(blob), rng)


def take(sequence, seen, count):
    rows, addresses, rejected = [], [], 0
    for address, row in sequence:
        assert len(row) == WIDTH
        if not accept(row, seen):
            rejected += 1
            continue
        rows.append(row)
        addresses.append(address)
        if len(rows) == count:
            return (np.frombuffer(b''.join(rows), dtype=np.uint8).reshape(count, WIDTH),
                    np.asarray(addresses, dtype=np.int32), rejected)
    raise ValueError(f'Only {len(rows)} disjoint excerpts for {count} requested')


def paired(ordinary, returns, first_schedule=SCHEDULE):
    assert ordinary.shape == (EPISODES, N, WIDTH)
    assert returns.shape == (EPISODES, BLOCKS, WIDTH)
    a, b = ordinary.copy(), ordinary.copy()
    changed = np.zeros(ordinary.shape[:2], bool)
    play_A = np.empty(EPISODES, bool)
    for e in range(EPISODES):
        rng = np.random.default_rng(first_schedule+e)
        indices = START + BLOCK*np.arange(BLOCKS) + rng.integers(BLOCK, size=BLOCKS)
        play_A[e] = bool(rng.integers(2))
        changed[e, indices] = True
        target = a if play_A[e] else b
        target[e, indices] = returns[e]
    assert np.array_equal(np.any(a != b, axis=-1), changed)
    return dict(A=a, B=b), dict(play_A=play_A, changed=changed)


def reserve_lanes(seen, path, pin):
    """Exclude both complete continuations, including stories replaced in either lane."""
    manifest = (path/'data.json').read_bytes()
    assert mt.digest(manifest) == pin
    hashes = json.loads(manifest)['sha256']
    with np.load(path/'data.npz') as data:
        for lane in 'AB':
            rows = data[lane]
            assert rows.shape == (EPISODES, N, WIDTH)
            assert mt.digest(rows.tobytes()) == hashes[lane]
            reserve(seen, rows.reshape(-1, WIDTH))


def prepare(tree, prior, pairs, out, *, seeds=(STORIES, PLAYS, SCHEDULE),
            shards=STORY_SHARDS, previous=None):
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    if out.exists():
        raise FileExistsError(out)
    for file in ('data.json', 'pg100.txt'):
        assert mt.digest((tree/file).read_bytes()) == F101[file]
    meta = json.loads((tree/'data.json').read_text())
    seen = history(prior, pairs)
    sources = dict(F128=F128, F133=F133)
    for name, (path, pin) in (previous or {}).items():
        reserve_lanes(seen, path, pin)
        sources[name] = pin
    print('Reserved', len(seen), 'old 48-byte spans')
    story_seed, play_seed, first_schedule = seeds
    rng = np.random.default_rng(story_seed)
    rows, positions, skipped_h = take(stories(rng, shards), seen, EPISODES*N)
    order = rng.permutation(len(rows))
    sequence = plays(tree, meta, np.random.default_rng(play_seed))
    play_rows, offsets, skipped_s = take(sequence, seen, EPISODES*BLOCKS)
    data, schedule = paired(rows[order].reshape(EPISODES, N, WIDTH),
                            play_rows.reshape(EPISODES, BLOCKS, WIDTH), first_schedule)
    schedule.update(stories=positions[order].reshape(EPISODES, N, 3),
                    plays=offsets.reshape(EPISODES, BLOCKS))
    report = dict(seeds=dict(stories=story_seed, plays=play_seed, first_schedule=first_schedule),
                  sources=dict(sources, book=F101['pg100.txt'], body=meta['S']['body'],
                               shards={int(k): shards[k] for k in np.unique(positions[:, 0])}),
                  accepted=dict(stories=len(rows), plays=len(offsets)),
                  rejected=dict(stories=skipped_h, plays=skipped_s),
                  sha256={k: mt.digest(v.tobytes()) for k, v in (data | schedule).items()})
    out.mkdir(parents=True)
    np.savez(out/'data.npz', **data)
    np.savez(out/'schedule.npz', **schedule)
    (out/'data.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    prepare(*map(Path, sys.argv[1:]))
