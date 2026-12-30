"""F235. Verify a failed Dense prerequisite without scoring the proposed readers."""
from pathlib import Path
import sys

import numpy as np
import torch

from crossed_graph import digest,write
import deep_names as study


@torch.inference_mode()
def verify(out,cache,archive,prior,base):
    assert __debug__
    setup = study.frozen.load(out/'setup.json')
    info,_ = study.inputs(cache,archive,prior,base)
    assert all(setup[k]==v for k,v in info.items())
    assert setup['cases']==digest(out/'cases.json')
    assert not study.admission(setup['observations'])
    assert study.frozen.load(study.SPEC)['plan_sha256']==digest(study.SPEC.with_suffix('.md'))
    records = {}
    rows,x = study.fixtures(out,cache)
    for seed in study.SEEDS:
        model = study.frozen.frozen(archive,int(seed))
        raw = study.scatter.score(model,rows,x,independent=True)
        ref = setup['dense'][seed]
        delta = float(abs(np.asarray(ref['scores'])-raw).max())
        left = raw[:,0,0]-raw[:,0,1]
        right = raw[:,1,1]-raw[:,1,0]
        matches = int(((left>0)&(right>0)).sum())
        assert matches==ref['both'] and delta<1e-6
        records[seed] = dict(matches=matches,n=len(rows),max_error=delta,
                             median=float(np.median((left+right)/2)))
        print(seed,records[seed],flush=True)
    assert any(2*r['matches']<r['n'] for r in records.values())
    write(out/'dense_audit.json',dict(setup=digest(out/'setup.json'),dense=records,
                                     code=digest(Path(__file__)),decision='blocked'))


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))
