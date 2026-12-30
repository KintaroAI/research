"""F400. Address, intervention and strict win controls."""
import numpy as np
import backtrack_probe as task


if __name__=='__main__':
    assert __debug__
    task.controls()
    assert not task.win(np.zeros((1,2,2)))[0]
    assert task.win(np.eye(2)[None])[0]
    assert not task.win(np.eye(2)[None,::-1])[0]
    t=task.paths(np.arange(384),task.schedule()['sample'])
    np.testing.assert_array_equal(t['Walk'][0],[-2,-1,0])
    print('Verified chronological predecessor reads, interventions, ties and decisions')
