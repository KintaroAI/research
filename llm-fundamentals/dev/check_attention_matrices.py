"""Rescore the full export with an independent FP64 matrix product."""
import hashlib
from pathlib import Path
import sys
import json
import numpy as np


def verify(folder):
    v = np.load(folder/'pack/report-1461-qkv.npy', mmap_mode='r')[1, 0, :, 2]
    answers = np.load(folder/'matrices/outputs.npz')
    native = np.load(folder/'pack/report-1461-outputs.npy', mmap_mode='r')[1, 0]
    checks = {}
    for name in ('Full', 'Tree'):
        path = folder/f'matrices/{name}.npy'
        p = np.load(path, mmap_mode='r')
        assert p.shape == (8192, 8192)
        err = 0.
        for start in range(0, 8192, 64):
            block = p[start:start+64].astype(np.float64)
            assert (block >= 0).all() and not np.triu(block, k=start+1).any()
            assert np.abs(block.sum(1)-1).max() < 1e-6
            y = block @ v
            err = max(err, float(np.abs(y-answers[name][start:start+64]).max()))
            if name == 'Full':
                assert np.abs(y-native[start:start+64]).max() < 1e-4
        assert err < 1e-6
        with path.open('rb') as f:
            checks[name] = dict(sha256=hashlib.file_digest(f, 'sha256').hexdigest(), max_error=err)
    (folder/'matrices/checks.json').write_text(json.dumps(checks, indent=2)+'\n')
    print(checks)


if __name__ == '__main__':
    verify(Path(sys.argv[1]))
