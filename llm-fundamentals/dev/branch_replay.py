"""F199. Diagnose eager repeatability and enforce deterministic execution for F196."""
from pathlib import Path
import sys
from unittest.mock import patch
import torch

import branch_cost as study
from crossed_graph import Step, flat, digest, write

SPEC = study.cost.HERE.parent/'tasks/00187-branch-replay.json'
BASE = study.provenance


def pair(arm,shape):
    """Same step twice without a graph. Neither execution shares optimizer state."""
    m,x,lr,meta = study.prepare(arm,shape,0,True)
    start = flat(m)
    other = study.model(arm,study.STARTS[0])
    assert torch.equal(start,flat(other))
    a,b = Step(m,x[0],False),Step(other,x[0],False)
    ra,rb = (s(x[0],lr[0]).tolist() for s in (a,b))
    assert study.cost.counters(a,1) and study.cost.counters(b,1)
    moved = float((flat(m)-start).norm())
    delta = float((flat(m)-flat(other)).norm())
    assert moved>0
    return dict(meta,moved=moved,delta=delta,relative=delta/moved,first=ra,second=rb)


def provenance(cache,archive):
    assert torch.are_deterministic_algorithms_enabled()
    with patch.object(study,'SPEC',SPEC):
        info = BASE(cache,archive)
    return dict(info,driver=digest(Path(__file__)),deterministic=True)


def main(mode,out,cache,archive):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    torch.use_deterministic_algorithms(True)
    with patch.object(study,'provenance',provenance):
        if mode!='preflight':
            return study.main(mode,out,cache,archive)
    out.mkdir(exist_ok=True,parents=True)
    info = provenance(cache,archive)
    diagnostic = {}
    for flag in (False,True):
        torch.use_deterministic_algorithms(flag)
        rows = [pair(arm,shape) for shape in study.SHAPES for arm in study.ARMS]
        diagnostic[str(flag)] = rows
        print('deterministic',flag,'maximum eager repeat gap',max(row['relative'] for row in rows),flush=True)
        write(out/'diagnostic.json',diagnostic)
    # Keep the original F196 checks, and append a separate repeat check.
    setup = study.controls(info,cache,archive)
    setup['observations'].append(dict(metric='max',group='repeat',value=max(row['relative'] for row in rows),
                                      count=len(rows)))
    setup['eager'] = diagnostic
    write(out/'setup.json',setup)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
