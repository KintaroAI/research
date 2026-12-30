"""F257. Rebuild every source digest from IDs and a byte list, without tokenizers."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        while raw := f.read(1024**2):
            h.update(raw)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def audit_split(path, pieces, offsets, source):
    """Independently parse on-disk little-endian IDs. Check every block boundary."""
    counts = np.zeros(len(pieces), dtype='i8')
    assert offsets[0] == [0, 0] and len(offsets) > 1
    recovered = sha256()
    packed = sha256()
    n = k = 0
    with path.open('rb') as f:
        for end, stop in offsets[1:]:
            assert 0 < stop-k <= end-n <= 65536
            raw = f.read(2*(stop-k))
            assert len(raw) == 2*(stop-k)
            packed.update(raw)
            ids = np.frombuffer(raw, dtype='<u2')
            assert ids.max() < len(pieces)
            counts += np.bincount(ids, minlength=len(pieces))
            block = b''.join(map(pieces.__getitem__, ids.tolist()))
            assert len(block) == end-n
            recovered.update(block)
            n, k = end, stop
        assert not f.read(1)
    assert recovered.hexdigest() == source['sha'] and n == source['nbytes']
    return dict(sha=packed.hexdigest(), source=source['sha'], bytes=n, tokens=k,
                payload_bytes=2*k, bytes_per_token=n/k, unused=counts.tolist().count(0),
                frequencies=counts.tolist(), blocks=len(offsets)-1)


def audit(out, data):
    setup = load(out/'setup.json')
    assert data['setup'] == digest(out/'setup.json')
    for name, expected in setup['artifacts'].items():
        assert digest(out/name) == expected
    pieces = [bytes.fromhex(x) for x in load(out/'pieces.json')]
    assert len(pieces) == len(set(pieces)) == 10000 and all(pieces)
    assert {bytes([b]) for b in range(256)} <= set(pieces)
    passed = True
    assert set(data['splits']) == {'train','validation','report'}
    for name, score in data['splits'].items():
        offsets = out/(name+'.offsets.json')
        result = audit_split(out/(name+'.bin'), pieces, load(offsets), setup['inputs'][name])
        assert dict(**result, offsets_sha=digest(offsets)) == score
        passed &= result['bytes'] >= 2*result['tokens']
        print(name, 'restored', result['bytes'], 'bytes', result['source'], flush=True)
    assert data['decision'] == ('success' if passed else 'negative')


if __name__ == '__main__':
    assert __debug__
    folder = Path(sys.argv[1])
    result = load(folder/'verified.json')
    assert result == load(folder/'scores.json')
    audit(folder, result)
