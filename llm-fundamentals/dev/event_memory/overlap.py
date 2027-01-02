"""Post-hoc F671 diagnostic. Which exact quartets pass only one of two tests?"""
from pathlib import Path
import json
import sys

import numpy as np

from .common import LENGTHS, dump
from .features import ARMS
from .geometry import normalized


def overlap(roots,out):
    table = {}
    for arm in ARMS:
        run = out/arm
        counts = table[arm] = {}
        expected = json.loads((run/'results.json').read_text())
        cosine = json.loads((run/'geometry.json').read_text())
        for k in LENGTHS:
            y = np.load(roots/f'study{k}.npz')['y']
            p = np.load(run/f'answers{k}.npz')['writer']
            keys = normalized(np.load(run/f'wire{k}.npy')).reshape(-1,4,128).astype('f8')
            # Diagonal entries must win in both rows and both columns.
            mat = keys[:,:2] @ keys[:,2:].transpose(0,2,1)
            diag = np.minimum(mat[:,0,0],mat[:,1,1])
            off = np.maximum(mat[:,0,1],mat[:,1,0])
            match = (diag-off)>1e-8
            event = (p==y).reshape(-1,12).all(1)
            assert event.sum()==expected[str(k)]['writer']['all']['quartets']
            assert match.sum()==cosine[str(k)]['scores']['all']['quartets']
            counts[k] = dict(both=int((event&match).sum()),event_only=int((event&~match).sum()),
                             cosine_only=int((~event&match).sum()),neither=int((~event&~match).sum()),
                             repeated_actor=int((p[:,0]==p[:,2]).sum()))
    dump(out/'overlap.json',table)
    for name,x in table.items():
        print(name,x[8],x[64])


if __name__=='__main__':
    overlap(*map(Path,sys.argv[1:]))
