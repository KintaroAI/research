"""F487. One identical order of valid 214-ID windows for every arm."""
import json
from pathlib import Path
import sys
import numpy as np

from audit257 import digest,load
from bitmerge_panel import exclude

STEPS,BATCH = 4096,256
START = 212000000


def examples(train,pieces,held,panels):
    invalid = np.array([bytes([10,10]) in s for s in pieces])
    invalid[held] = True
    bad = invalid[train[START:]]
    boundary = np.array([s.endswith(bytes([10])) for s in pieces])[train[START-1:-1]]
    boundary &= np.array([s.startswith(bytes([10])) for s in pieces])[train[START:]]
    bad |= boundary
    bad[:-1] |= boundary[1:]
    total = np.empty(len(bad)+1,dtype='i4')
    total[0] = 0
    np.cumsum(bad,dtype='i4',out=total[1:])
    starts = np.flatnonzero(total[214:]==total[:-214]).astype('i4')+START
    prefixes = (train[starts[:,None]+j+np.arange(8)].view('V16').ravel() for j in (0,48,96,144))
    valid = starts[~np.logical_or.reduce(list(exclude(panels,prefixes)))]
    chosen = np.random.default_rng(4871).permutation(valid)[:STEPS*BATCH]
    assert len(np.unique(chosen))==STEPS*BATCH
    return len(starts),len(valid),chosen


def prepare(out,root):
    out.mkdir(exist_ok=True,parents=True)
    corpus = root/'exp_00257/001_corpus'
    train = np.memmap(corpus/'train.bin',mode='r',dtype='<u2')
    pieces = [bytes.fromhex(z) for z in load(corpus/'pieces.json')]
    with np.load(root/'exp_00469/001_bitmerge/selection.npz') as z:
        panels = [z[k] for k in ('pilot','base','other')]
    with np.load(root/'exp_00484/001_edgepack/selection.npz') as z:
        panels.append(z['novel'])
    with np.load(root/'exp_00440/001_courier/inputs.npz') as z:
        original,n,starts = examples(train,pieces,z['held'],panels)
    with (out/'selection.npz').open('xb') as f:
        np.savez(f,starts=starts)
    with (out/'source.json').open('x') as f:
        json.dump(dict(original=original,eligible=n,sha=digest(out/'selection.npz')),f,sort_keys=True)
    print('Eligible windows',original,'after disjoint prefixes',n,'used',len(starts))


if __name__=='__main__':
    assert __debug__
    prepare(*map(Path,sys.argv[1:3]))
