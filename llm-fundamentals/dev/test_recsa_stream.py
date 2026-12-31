"""CPU checks of F531 eligibility, mixture orientation, forecast causality and verdicts."""
import numpy as np
import torch

import recsa_assignment_rules
import recsa_stream_read as reader
import recsa_stream_stats as stats
import recsa_utility_model as model

eq = np.testing.assert_array_equal


def checks():
    address, wave = stats.route(np.array([[0,2,6,7],[1,6,7,3]]), [0,1,2,3], (1,2), 2)
    eq(address, [[0,-1,1,-1],[-1,0,-1,3]])
    eq(wave, [1,1,1,2])
    for n in (1, 2, 31, 32, 33, 512):
        p = reader.pad(np.arange(n)[:, None], 32)
        eq(p[:n, 0], np.arange(n))
        assert len(p) == (n+31)//32*32
    assert reader.WORK['Soft'] == reader.WORK['Two'] == 127+255+2*(159+127)+63+95
    assert reader.WORK['Legacy'] == 127+255+2*(95+127+159)+63+95
    assert reader.WORK['Three'] == reader.WORK['Linear'] == reader.WORK['Two']+255
    assert reader.WORK['Single'] == 127+255+2*159+95
    rng = np.random.default_rng(531)
    rule = dict(beta=[0,1,1], mean=[0,0], sd=[1,1], threshold=.5)
    scorers = (np.zeros(7), np.ones(7), rule, model.start().eval(),
               recsa_assignment_rules.Linear().double().eval())
    obs, ref = rng.random((8,2,96)), rng.random((8,64))
    k, v = rng.random((8,2,128)), rng.random((8,128))
    x = reader.priors(scorers, obs, ref, k, v)
    y = reader.priors(scorers, obs[:, ::-1], ref, k[:, ::-1], v)
    for name in reader.PRICED:
        np.testing.assert_allclose(x[name], y[name][:, [0,2,1]], atol=1.e-12, rtol=0)
    eq(x['Soft'], x['Legacy'])
    eq((x['Two'] > 0).sum(1), np.full(8,2))
    eq(x['Three'][:, 0], x['Two'][:, 0])
    price = rng.random((8,3,32))
    for w in x.values():
        before = model.issued(w, price)
        changed = price.copy()
        changed[:, :, 13:] += 1.
        eq(before[:, :13], model.issued(w, changed)[:, :13])
        np.testing.assert_allclose(before.sum(1), -np.log2((w*2.**(-price.sum(2))).sum(1)))
    ok = stats.decision([.001, .0001, .0015], [.0001, 0., .004], 1.10, .90)
    assert set(ok.values()) == {'success'}
    assert stats.decision([.001, 0], [0, 0, 0], 1., 1.)['forecast'] == 'inconclusive'
    assert stats.decision([.00099, .0002], [0, 0, 0], 1., 1.)['forecast'] == 'negative'
    assert stats.decision([.002, .001], [0, 0, .005], 1., 1.)['forecast'] == 'inconclusive'
    assert stats.decision([.002, .001], [.005,0,.006], 1., 1.)['forecast'] == 'negative'
    assert stats.decision([.002, .001], [0,0,0], 1.101, .901) == dict(
        forecast='success', practical='negative', pricing='negative')


if __name__ == '__main__':
    torch.set_num_threads(1)
    checks()
    print('Eligibility, pricing budgets, priors, orientation, causal mixture and gates passed.')
