"""F489. Earlier-leaf choice, deterministic ties, displacement and verdict limits."""
import numpy as np
import torch
from recsa_proposal import choose,nearby,decide


def fixtures():
    ids = torch.tensor([[0,1,2,3],[6,7,8,9],[0,1,2,3],[5,6,7,8]])
    z = torch.tensor([[1,1,7,9],[4,5,6,7],[1,2,3,4],[4,4,3,2.]],dtype=torch.float32)
    pos = torch.tensor([2,8,0,8])
    assert choose(ids,z,pos).tolist()==[0,7,0,5]
    np.testing.assert_array_equal(nearby(np.array([[9,41],[9,41]]),np.array([40,41])),[[9,9],[41,9]])
    ref = dict(Free=dict(wins=80),Relay=dict(wins=72))
    v = dict(Relay=dict(wins=25,both=32),changes={'Free':[10,1,17]},combined=[1,1,1])
    assert set(decide(ref,v,25).values())=={'success'}
    ref['Relay']['wins'] = 71
    assert decide(ref,v,25)['joint']=='negative' and decide(ref,v,25)['interrupted']=='success'
    v['changes']['Nearby'] = [11,0,22]
    assert decide(ref,v,25)['interrupted']=='inconclusive'
    v['Relay']['both'] = 31
    assert decide(ref,v,25)['interrupted']=='negative'


if __name__=='__main__':
    fixtures()
    print('F489 eligibility, shift and decisions passed.')
