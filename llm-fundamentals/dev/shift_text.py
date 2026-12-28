"""F118. Paired F109 renderings in the original passage order."""
import json
from pathlib import Path

import numpy as np

import matched_text as mt

METADATA = '15e882329f6177aaa085458c51a1047284280d72ef2c3c25f4cd1fe704b0fcdd'
TRAIN, HELD, WIDTH = 65536, 512, 129


def reverse_words(blob: bytes) -> bytes:
    """Reverse each word of an already normalized story, preserving spaces."""
    return b' '.join(word[::-1] for word in blob.split(b' '))


def render(base: Path):
    """Return 65,536 H practice then 512 H probe rows of 129 bytes per spelling."""
    metadata = (base/'data.json').read_bytes()
    assert mt.digest(metadata) == METADATA
    info = json.loads(metadata)
    with np.load(base/'data.npz') as z:
        assert {k: mt.digest(z[k].tobytes()) for k in z.files} == info['hashes']
        plain = np.vstack((z['train'], z['test'][-HELD:]))
        location = z['offsets']
    assert plain.shape == (TRAIN+HELD, WIDTH) and plain.dtype == np.uint8
    assert location.shape == (len(plain), 3) and set(location[:, 0]) == {4, 5}

    # A partial word at either edge must inherit its true story spelling.
    reversed_rows = np.empty_like(plain)
    for shard in (4, 5):
        path = mt.FILES['data03'][0].with_name(f'data{shard:02}.json')
        raw = path.read_bytes()
        assert mt.digest(raw) == info['sources'][str(shard)]
        records = json.loads(raw)
        del raw
        for j in np.flatnonzero(location[:, 0] == shard):
            _, position, offset = location[j]
            record = records[position]
            assert record['source'] == mt.TAGS['H']
            story = mt.normalize(record['story'])
            assert story[offset:offset+WIDTH] == plain[j].tobytes()
            other = reverse_words(story)
            assert reverse_words(other) == story
            reversed_rows[j] = np.frombuffer(other, np.uint8, WIDTH, int(offset))
        del records
    rows = {'Plain': plain}
    for key in ('io', 'rs'):
        a, b = map(ord, key)
        table = np.arange(256, dtype=np.uint8)
        table[a], table[b] = b, a
        rows[key] = table[plain]
    rows['Reverse'] = reversed_rows
    for values in rows.values():
        assert values.flags.c_contiguous and np.array_equal(values == 32, plain == 32)
    return rows


def held_indices():
    """506 paired H probe indices after the F118 preflight exclusions."""
    return np.delete(np.arange(HELD), [61, 164, 214, 238, 344, 374])


def check_overlap(rendered, old_tests):
    """Exclude every open-probe 48-byte window from all H practice renderings."""
    assert old_tests.shape == (2560, WIDTH) and old_tests.dtype == np.uint8
    assert set(rendered) == {'Plain', 'io', 'rs', 'Reverse'}
    probes = np.vstack([old_tests] + [x[TRAIN+held_indices()] for x in rendered.values()])
    banned = {row[j:j+48] for row in map(bytes, probes) for j in range(WIDTH-47)}
    for style, rows in rendered.items():
        assert rows.shape == (TRAIN+HELD, WIDTH) and rows.dtype == np.uint8
        for i, row in enumerate(map(bytes, rows[:TRAIN])):
            if any(row[j:j+48] in banned for j in range(WIDTH-47)):
                raise ValueError(f'48-byte probe overlap in {style} training row {i}')
