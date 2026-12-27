"""F00033. Matched byte corpora and hidden, balanced visits for the writing test."""
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np

TRAIN = 786_433
PROBE = 65_537
BLOCK = 128
BASE = Path(__file__).resolve().parent
FILES = {
    'S': (BASE.parent / '00001-karpathy-gpt-local' / 'input.txt',
          '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'),
    'data03': (BASE / 'data/tinystories/TinyStories_all_data/data03.json',
               '1ae85e1df2348ded60ddf89d55907c7dfa7a3ab15e5fab11eb5a8cedf11bc137'),
    'data00': (BASE / 'data/tinystories/TinyStories_all_data/data00.json',
               'f70e719a1dc8c4a0108cf88007abaff4665716d5191759a6c93200ba71b10074'),
}
TAGS = {'G': 'GPT-4', 'H': 'GPT-3.5'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(key):
    path, expected = FILES[key]
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f'Unexpected corpus {key}')
    return raw


def normalize(text):
    return ' '.join(re.findall('[a-z]+', text.lower())).encode('ascii')


def stories(shard, first):
    # The first 5,000 rows after the offset contain more than enough for both sources.
    rows = json.loads(read(shard))[first:first+5000]
    return {key: b' '.join(s for row in rows if row['source'] == tag
                           and (s := normalize(row['story']))) for key, tag in TAGS.items()}


def matches(probe, train):
    """All maximal contiguous >=128-byte matches at arbitrary byte offsets."""
    # Every match contains at least one complete 64-byte aligned training interval.
    anchor = BLOCK // 2
    index = {}
    for i in range(len(probe)-anchor+1):
        index.setdefault(probe[i:i+anchor], []).append(i)
    hits = set()
    for source, raw in train.items():
        for k in range(0, len(raw)-anchor+1, anchor):
            for i in index.get(raw[k:k+anchor], ()):
                left, right = 0, anchor
                while left < min(i, k) and probe[i-left-1] == raw[k-left-1]:
                    left += 1
                while i+right < len(probe) and k+right < len(raw) and probe[i+right] == raw[k+right]:
                    right += 1
                if left + right >= BLOCK:
                    hits.add((i-left, i+right, source, k-left, k+right))
    return sorted(hits)


def clean_probe(raw, train, size=PROBE):
    """Discard whole target blocks touched by a match. Rescan every new seam."""
    if size <= 1 or (size-1) % BLOCK:
        raise ValueError('Need one input byte and complete target blocks')
    ids = list(range((len(raw)-1)//BLOCK))
    need = (size-1)//BLOCK
    excluded, passes = set(), []
    while len(ids) >= need:
        chosen = ids[:need]
        probe = raw[:1] + b''.join(raw[1+i*BLOCK:1+(i+1)*BLOCK] for i in chosen)
        hits = matches(probe, train)
        if not hits:
            return probe, dict(excluded_blocks=sorted(excluded), excluded_count=len(excluded),
                               excluded_bytes=BLOCK*len(excluded), exclusions=passes)
        drop = set()
        for lo, hi, *_ in hits:
            drop.update(chosen[max(0, lo-1)//BLOCK:(hi-2)//BLOCK+1])
        passes.append(dict(matches=[list(item) for item in hits], blocks=sorted(drop)))
        excluded.update(drop)
        ids = [i for i in ids if i not in drop]
    raise ValueError('Could not fill a disjoint probe')


def corpora():
    raw = read('S')
    split = len(raw)*9//10
    training = {'S': normalize(raw[:split].decode()), **stories('data03', 0)}
    reserve = {'S': normalize(raw[split:].decode()), **stories('data00', 5000)}
    train = {k: text[:TRAIN] for k, text in training.items()}
    probes = {}
    meta = dict(raw={k: checksum for k, (_, checksum) in FILES.items()}, post={},
                shakespeare_split=split, story_rows=dict(data03=[0, 5000], data00=[5000, 10000]))
    for key, text in train.items():
        probe, audit = clean_probe(reserve[key], train)
        if (len(text) != TRAIN or len(probe) != PROBE or b'  ' in text or b'  ' in probe):
            raise ValueError(f'Invalid normalized corpus {key}')
        probes[key] = probe
        meta['post'][key] = dict(train=digest(text), probe=digest(probe), train_bytes=len(text),
                                 probe_bytes=len(probe), unfiltered=digest(reserve[key][:PROBE]),
                                 **audit)
    return train, probes, meta


def permuted(name, data):
    """Each source has a fixed permutation across pairs, visits and starting orders."""
    if len(data) != PROBE:
        raise ValueError('Unexpected probe length')
    parts = [data[i:i+BLOCK] for i in range(1, PROBE, BLOCK)]
    random.Random(2733 + ord(name)).shuffle(parts)
    return b''.join(parts)


def visits(scale):
    """Draw lengths independently, truncating the final visit per side for balance."""
    rng = random.Random(2733 + scale)
    spans = []
    for role in (0, 1):
        start = 0
        while start < PROBE-1:
            end = min(start + rng.randint(scale//2, 3*scale//2), PROBE-1)
            spans.append((role, start, end))
            start = end
    # Randomize whole visits so even neighboring same-source visits splice together
    # unrelated parts. The opposite order mirrors these role labels exactly.
    while True:
        rng.shuffle(spans)
        if spans[0][0] == 0 and all(a[0] != b[0] or a[2] != b[1]
                                   for a, b in zip(spans, spans[1:])):
            return spans


def stream(pair, probes, scale, first):
    if pair not in ('SG', 'GH') or scale not in (512, 64) or first not in (0, 1):
        raise ValueError('Unsupported F00033 condition')
    data = [permuted(k, probes[k]) for k in pair]
    pieces = []
    labels = np.empty(2*(PROBE-1), dtype=np.uint8)
    splice = np.zeros(len(labels), dtype=bool)
    pos = 0
    for role, lo, hi in visits(scale):
        source = role ^ first
        pieces.append(data[source][lo:hi])
        splice[pos] = pos != 0
        labels[pos:pos+hi-lo] = source
        pos += hi-lo
    return b''.join(pieces), labels, splice
