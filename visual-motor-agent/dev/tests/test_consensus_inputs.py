import numpy as np
import consensus_inputs as I


def test_majority_and_first():
    losses = np.zeros((3,7,2),np.float32)
    losses[1,:3] = 1
    losses[2,3:] = 1
    votes,flags,chosen,different = I.choose(losses,1,np.ones((3,1)))
    assert votes.sum(-1).tolist()==[0,3,4]
    assert flags.tolist()==[[False,True,False],[False,False,True]]
    assert chosen.tolist()==[[0,1,0],[0,0,1]]
    assert different.tolist()==[1,2]
    assert {500,1000,1500}<=set(I.readings(different))


def test_boundary_threshold():
    _,flags,_,different = I.choose(np.full((3,7,2),.5),1,np.ones((3,1)))
    assert not flags.any() and not len(different)
