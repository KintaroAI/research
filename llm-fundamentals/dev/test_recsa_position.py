"""F503. Fixed-position identities and gate boundary behavior."""
import numpy as np
import torch
import recsa_scales as s


def fixtures(device='cpu'):
    for arm in s.NAMES:
        assert torch.equal(s.rotations(arm,4096,device),s.prompt.bench.rotations(4096,device))
        j = np.arange(32)
        exponent = {'Original':np.zeros(32),'Uniform':np.ones(32),
                    'Graded':j/31,'Bands':np.clip((j-15)/9,0,1)}[arm]
        freq = s.frequency(arm,16384,device).cpu().numpy()
        np.testing.assert_allclose(freq,np.power(10.,-j/8)*4.**-exponent,rtol=4.e-7)
    assert torch.equal(s.rotations('Original',16384,device),s.prompt.bench.rotations(16384,device))
    assert s.interval(np.ones(8))==[1,1,1]
    scores = np.array([[[2,1],[1,2]],[[0,0],[1,2]],[[1,2],[1,2]]])
    np.testing.assert_array_equal(s.strict(scores),[1,0,0])
    def result(pairs=72,low=1,cost=.029):
        r = dict(margin=[.1,.01,.2],Lead=dict(pairs=pairs,gain=[10,low,11]),extra=[.01,0,cost])
        return s.decide(r,80)
    assert result()==dict(recovery='success',practical='success')
    assert result(71)['recovery']=='negative'
    assert result(low=0)['recovery']=='inconclusive'
    assert result(cost=.03)['practical']=='inconclusive'


if __name__=='__main__':
    fixtures()
    print('Frequencies, scores, ordinary and paired thresholds passed')
