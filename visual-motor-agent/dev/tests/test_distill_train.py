import numpy as np
import torch

from distill_train import generate,record,schedule


class PlusOne:
    def ahead_block(self,z):
        return torch.ones_like(z[:,:2])


def test_roll_replaces_all_context_and_targets_follow():
    x = torch.arange(6,dtype=torch.float32).view(1,6,1,1,1)
    z,y = generate(PlusOne(),x,True)
    assert z.flatten().tolist()==[6,6,7,7,8,8]
    assert y.flatten().tolist()==[9,9]
    raw,b = generate(PlusOne(),x,False)
    assert torch.equal(x,raw) and b.flatten().tolist()==[6,6]
    r,digest = record(z.numpy(),y.numpy())
    np.testing.assert_allclose(r,np.sqrt(2/5))
    assert not np.array_equal(digest,record(z.numpy(),b.numpy())[1])


def test_draw_count_survives_skips():
    writes = np.array([2]*7+[3]*31+[0,1,2]+[2]*8+[3,2])
    np.testing.assert_array_equal(schedule(writes),[41,49])
