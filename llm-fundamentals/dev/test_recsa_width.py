"""F508. Latest chronological groups under a sixteen-branch limit."""
from unittest.mock import patch
import torch
import numpy as np

import recsa_reserve as r
from recsa_widthscore import passes,paired


def fixtures():
    x = torch.randn(1,1,4096,8)
    keys,_,_ = r.core.build(x,None,None,8,8)
    times = torch.arange(4096)
    with patch.dict(r.RULES,Recent16=(16,16)):
        for lvl,ix,_,valid,kept in r.candidates(keys,x,times,'Recent16'):
            for t in range(4096):
                row = ix[0,0,t,valid[0,0,t]]
                end = t//(8**lvl)+1
                opened = ix[0,0,t,(valid[0,0,t]&~kept[0,0,t])] if lvl else row
                start = max(0,end-16) if lvl else max(0,t//8-15)*8
                assert opened.tolist()==list(range(start,end))
                assert row[-1]==end-1
    assert paired(np.ones(8))==[1.,1.,1.]
    def test(same=0,lower=0,bit=.01,error=.004):
        return passes(dict(overlap=[same,lower,1],extra=[.01,0,bit],error=[.003,0,error]))
    assert test()==dict(standard='success',strict='inconclusive')
    assert test(3,1)['strict']=='success'
    assert test(-1)['standard']=='negative'
    assert test(bit=.02)['standard']=='inconclusive'
    assert test(error=.005)['standard']=='inconclusive'


if __name__=='__main__':
    fixtures()
    print('Chronological openings, strict overlaps and thresholds passed')
