"""F170. Construct unseen spellings from F166 exposure and F168 open inputs only."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import re

import numpy as np
import torch


SEEDS = (1461, 1462)
T, N, DRAWS = 512, 3200000, 80000
COUNTS = (64, 89, 72)
FAMILIAR = ['Lily', 'Lucy']
CONSONANTS = 'bcdfghjklmnpqrstvwxz'
# Pin the open F168 selector output before reading any score. Last 32 are pilots.
F168_ROWS = 'c6f0922b2ec25ca42c78ba41777947bb3a032abe9dfb217a193a3c6f53a19fcf'
F168_BYTES = '0779fae5d284754193087c9c1edce4a20f673786a1d659b8d0237295b0f80031'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def training_rows(raw, indices, independent):
    """Every four-byte substring of a 513-byte row occurs in its input or target."""
    assert raw.dtype == np.uint8 and len(raw) == N*T+1
    if independent:
        x = np.asarray(raw[:-1]).reshape(-1, T)[indices]
        y = np.asarray(raw[1:]).reshape(-1, T)[indices]
        assert np.array_equal(x[:, 1:], y[:, :-1])
        return np.column_stack((x, y[:, -1]))
    return np.lib.stride_tricks.sliding_window_view(raw, T+1)[::T][indices]


def spellings(rows, independent):
    """Match overlapping substrings, including embedded and mixed-case spellings."""
    if independent:
        pattern = re.compile(r'(?=([a-z][iu][a-z]y))')
        return {word for row in rows
                for word in pattern.findall(bytes(row).decode('utf8', 'replace').casefold())}
    # A separator prevents adjacent batch rows from creating an artificial name.
    # A window may begin or end inside a UTF-8 character.
    seen = set()
    for i in range(0, len(rows), 4096):
        text = b'\0'.join(rows[i:i+4096]).decode('utf8', 'replace').casefold().encode()
        b = np.frombuffer(text, dtype='u1')
        hit = ((b[1:-2] == ord('i')) | (b[1:-2] == ord('u'))) & (b[3:] == ord('y'))
        for j in np.flatnonzero(hit):
            word = text[j:j+4]
            if word.isalpha():
                seen.add(word.decode())
    return seen


def exposure(cache, full, independent):
    setup, report = read(full/'setup.json'), read(full/'verified.json')
    assert digest(full/'setup.json') == report['setup']
    manifest = read(cache/'manifest.json')
    assert digest(cache/'manifest.json') == report['manifest']
    assert all(setup['stream']['corpus'][k] == v for k, v in manifest.items())
    raw = np.memmap(cache/'train.bin', mode='r', dtype='u1')
    meta = manifest['train']
    assert len(raw) == meta['nbytes'] == N*T+1 and sha256(raw).hexdigest() == meta['sha']
    seen, streams = set(), {}
    for seed in SEEDS:
        rng = torch.Generator().manual_seed(seed)
        indices = torch.randperm(N, generator=rng)[:DRAWS].numpy()
        draws = sha256(indices.astype('<i8', copy=False)).hexdigest()
        assert draws == setup['draws'][str(seed)] and len(np.unique(indices)) == DRAWS
        for width in ('1024', '2048'):
            group = report['widths'][width]
            assert group['complete']
            for arm in ('Cycle', 'Fixed', 'Dense', 'Butterfly'):
                fit = group['fits'][f'{arm}-{seed}']
                assert fit['seed'] == seed and fit['draws'] == draws
                assert fit['status'] == 'complete' and fit['step'] == 20000
                assert fit['targets'] == DRAWS*T
        rows = training_rows(raw, indices, independent)
        assert rows.shape == (DRAWS, T+1)
        seen.update(spellings(rows, independent))
        streams[str(seed)] = dict(draws=draws, rows=DRAWS, row_bytes=T+1,
                                  sha=sha256(rows).hexdigest())
    return seen, manifest, streams


def reconstruct(row, original, pair):
    """Independently assemble the four counterfactuals from the original spelling."""
    a, b = row['first'], row['target']
    assert 0 <= a <= b-4 and b+4 <= T and row['gap'] == b-a-4
    assert row['group'] == int(row['gap'] >= 128)+int(row['gap'] >= 256)
    before, between = original[:a], original[a+4:b]
    old = FAMILIAR[row['original']].encode()
    assert original[a:a+4] == original[b:b+4] == old and not any(original[b+4:])
    mask = (before+b'\0'+between).decode()
    assert sha256(' '.join(mask.split()).casefold().encode()).hexdigest() == row['template']
    variants = [before+left.encode()+between+right.encode()+bytes(T-b-4)
                for left in pair for right in pair]
    return np.frombuffer(b''.join(variants), dtype='u1').reshape(2, 2, T)


def familiar(names, manifest):
    case = read(names/'inputs.json')
    encoded = json.dumps(case['rows'], sort_keys=True, separators=(',', ':')).encode()
    assert sha256(encoded).hexdigest() == F168_ROWS and len(case['rows']) == 402
    assert case['shards'] == manifest['shards']
    assert case['selector'] == digest(Path(__file__).with_name('check_story_name.py'))
    assert case['ids'] == digest(names/'inputs.npy')
    ids = np.load(names/'inputs.npy', allow_pickle=False)
    assert ids.shape == (402, 2, 2, T) and ids.dtype == np.uint8
    assert sha256(ids).hexdigest() == case['sha'] == F168_BYTES
    if (names/'verified.json').exists():
        verified = read(names/'verified.json')
        assert verified['rows'] == case['rows'][:370]
        assert verified['setup'] == digest(names/'setup.json')
        assert read(names/'setup.json')['inputs'] == digest(names/'inputs.json')
    rows, originals = [], []
    for i, row in enumerate(case['rows'][:370]):
        if row['pair'] == FAMILIAR:
            j = row['original']
            original = ids[i, j, j].tobytes()
            assert np.array_equal(ids[i], reconstruct(row, original, FAMILIAR))
            originals.append(original)
            rows.append(dict(row, source=i))
    assert [r['group'] for r in rows] == [g for g, n in enumerate(COUNTS) for _ in range(n)]
    assert len({r['doc'] for r in rows}) == len(rows)
    return rows, ids, originals


def design(excluded):
    """One distinct initial per pair. Spread excess assignments across groups."""
    rng = random.Random(170)
    initials = list(CONSONANTS.upper())
    rng.shuffle(initials)
    pairs = []
    for a in initials:
        candidates = [[a+'i'+b+'y', a+'u'+c+'y'] for b, c in product(CONSONANTS, repeat=2)
                      if b != c and a.lower()+'i'+b+'y' not in excluded
                      and a.lower()+'u'+c+'y' not in excluded]
        if candidates:
            pairs.append(rng.choice(candidates))
        if len(pairs) == 16:
            break
    assert len(pairs) == 16 and len({s for pair in pairs for s in pair}) == 32
    assignments, balance = [], []
    for n in COUNTS:
        group = [(len(assignments)+i) % 16 for i in range(n)]
        rng.shuffle(group)
        assignments.extend(group)
        balance.append([group.count(j) for j in range(16)])
        assert max(balance[-1])-min(balance[-1]) <= 1
    return pairs, assignments, balance


def replace(rows, old_ids, originals, pairs, assignments, independent):
    ids = np.empty((len(rows), 2, 2, T), dtype='u1')
    for i, (row, raw, number) in enumerate(zip(rows, originals, assignments, strict=True)):
        pair = pairs[number]
        row['pair'] = list(pair)
        if independent:
            ids[i] = reconstruct(row, raw, pair)
        else:
            ids[i] = old_ids[row['source']]
            a, b = row['first'], row['target']
            for j, name in enumerate(pair):
                word = np.frombuffer(name.encode(), dtype='u1')
                ids[i, j, :, a:a+4] = word
                ids[i, :, j, b:b+4] = word
    return ids


def check_changes(rows, old_ids, ids):
    """Validate every edited span and all untouched bytes, including right padding."""
    errors = 0
    for row, block in zip(rows, ids, strict=True):
        pair = row['pair']
        a, b = row['first'], row['target']
        rest = np.ones(T, dtype=bool)
        rest[a:a+4] = rest[b:b+4] = False
        errors += int(not np.array_equal(block[..., rest], old_ids[row['source']][..., rest]))
        for j, name in enumerate(pair):
            for k in range(2):
                seq = block[j, k].tobytes()
                prefix = seq[:b].decode().casefold()
                errors += int(seq[a:a+4] != name.encode() or seq[b:b+4] != pair[k].encode())
                errors += int(prefix.count(name.lower()) != 1 or pair[1-j].lower() in prefix)
    return errors


def prepare(cache, full, names, independent=False):
    seen, manifest, streams = exposure(cache, full, independent)
    rows, old_ids, originals = familiar(names, manifest)
    pairs, pair_ids, balance = design(seen | spellings(originals, independent))
    occurrences = sum(word.lower() in seen for pair in pairs for word in pair)
    assert occurrences == 0
    ids = replace(rows, old_ids, originals, pairs, pair_ids, independent)
    errors = check_changes(rows, old_ids, ids)
    assert errors == 0
    info = dict(pairs=pairs, seed=170, counts=list(COUNTS), balance=balance,
                occurrences=occurrences, errors=errors, streams=streams,
                manifest=digest(cache/'manifest.json'), train=manifest['train']['sha'],
                full=digest(full/'verified.json'), inputs=digest(names/'inputs.json'),
                familiar=F168_BYTES, invented=sha256(ids).hexdigest())
    return rows, ids, pair_ids, info
