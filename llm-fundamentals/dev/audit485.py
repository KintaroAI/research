"""F485. Audit every learned Q/K slice and run the F461 numerical checks on CPU."""
from pathlib import Path
import sys

import numpy as np
import torch

from audit461 import audit
from audit257 import digest,load


def check(out,f435,f446):
    audit(out,f435,f446)
    original = f435/'LearnedLong-16384.pt'
    assert digest(original)==load(f435/'verified.json')['LearnedLong']['states'][-1]
    start = torch.load(original,map_location='cpu',weights_only=True)
    assert sum(p.numel() for p in start.values())==load(out/'verified.json')['parameters']
    for arm in ('LearnedAddress','LearnedOffset'):
        counts = []
        for step in (512,2048,8192,16384,32768):
            current = torch.load(out/f'{arm}-{step}.pt',map_location='cpu',weights_only=True)
            assert set(current)==set(start)
            for k,actual in current.items():
                assert actual.shape==start[k].shape and torch.isfinite(actual).all()
                if k!='layers.3.qkv.weight':
                    assert torch.equal(actual,start[k])
                    continue
                changed = (actual!=start[k]).view(3,4,64,256)
                assert not changed[:,1:].any() and not changed[2].any()
                assert changed[:2,0].any(-1).all()
                counts.append(int(changed.sum()))
        np.testing.assert_array_equal(counts,np.load(out/f'{arm}-train.npz')['moved'])
        print(arm,counts,'No outside movement')


if __name__=='__main__':
    assert __debug__
    check(*map(Path,[sys.argv[1],sys.argv[-3],sys.argv[-1]]))
