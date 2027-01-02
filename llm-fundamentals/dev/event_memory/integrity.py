"""Audit exact literal identities separately from access through the whole grammar."""
import sys
from pathlib import Path

import numpy as np
from .common import LENGTHS, dump


def integrity(out):
    details = {}
    for k in LENGTHS:
        with np.load(out/f'study{k}.npz') as panel:
            pos = panel['pos']
            form = panel['template']
            good = panel['x'] == panel['decoded']
            root = panel['root']
        event = good.reshape(len(pos), -1, 8)[np.arange(len(pos)),pos]
        slots = np.array([(1,4,6),(6,4,1)]*3 + [(1,5,3),(6,4,0)])
        literal = np.take_along_axis(event,slots[form],axis=1)
        collapsed = (root[::2] == root[1::2]).all(axis=(1,2))
        details[k] = dict(rows=len(pos),literal=literal.sum(0).tolist(),
                          joint=int(literal.all(1).sum()),identical_reversals=int(collapsed.sum()))
    dump(out/'integrity.json',details)
    print(details)


if __name__=='__main__':
    integrity(Path(sys.argv[1]))
