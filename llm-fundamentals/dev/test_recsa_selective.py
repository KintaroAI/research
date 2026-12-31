"""F537. Known signals, permissions, cohort controls and cost checks."""
import numpy as np
import recsa_selective_gate as gate
import recsa_selective_stats as stats
from recsa_selective_time import charges

eq = np.testing.assert_array_equal


def checks():
    rng = np.random.default_rng(537)
    n = 192
    q = rng.integers(0, 500, (n,96))
    records = rng.integers(0,500,(n,2,128))
    tables = (np.linspace(.25,8.,500), np.arange(500)%5 != 0)
    eq(gate.distinct(np.array([[5,3,5,5,1]])), [[1,1,0,0,1]])
    before = gate.prompt(q,tables)
    sim = rng.random((n,2))
    after = gate.evidence(q,before,records,sim,tables)
    eq(after,gate.evidence(q,before,records[:,::-1],sim[:,::-1],tables))
    eq(after[:33],gate.evidence(q[:33],before[:33],records[:33],sim[:33],tables))
    assert after.shape == (n,59) and before.shape == (n,25)
    # A monotone ranking, constant column and known flat optimum.
    x = np.column_stack((np.arange(n),np.ones(n)))
    high = np.arange(n) >= n//2
    z = gate.fit(x, high.astype('f8'), (~high).astype('f8'))
    assert (np.diff(gate.evaluate(z,x)) > 0).all() and z['b'][2] == 0.
    flat = gate.fit(x,np.full(n,2.),np.full(n,4.))
    np.testing.assert_allclose(flat['b'],[-np.log(2.),0.,0.],atol=1.e-12,rtol=0)
    gained = before[:, 2]-before[:, 2].mean()+sim.max(1)-.6
    rules = gate.train(before,after,sim,gained,sim.max(1) > .8)
    see, use, _ = gate.all_routes(q,records,sim,tables,rules)
    for name in gate.NAMES:
        mask, prompt = gate.front(name, q, rules, tables)
        eq(mask,see[name])
        if mask.any():
            b = None if prompt is None else prompt[mask]
            eq(gate.back(name,q[mask],b,records[mask],sim[mask],rules,tables), use[name][mask])
        assert not (use[name] & ~mask).any()
    assert (use['Before'] == see['Before']).all()
    eq(use['After'], use['Fast'])
    assert (see['After'] & ~use['After']).any()
    for method in gate.SELECT:
        sizes = [int(use[gate.key(method,k)].sum()) for k in gate.LEVELS]
        assert max(abs(np.asarray(sizes)-[48,96,144])) <= 1
    assert charges(512,0,0,False)['actual'] == 127*512
    assert charges(512,512,512,False)['actual'] == 1112*512
    assert charges(512,512,512,True)['actual'] == 795*512
    assert charges(512,45,33,False)['actual'] == 127*512+286*96+413*64
    assert charges(512,45,33,False)['encoded'] == 512
    # Matched call rates in unequal strata, same story has both support conditions.
    grouped = np.array([0,0,1,1,1])
    delta = np.arange(5.)[:,None]
    active = np.zeros((5,2,2))
    active[0,0] = 1.
    active[4,1] = 1.
    base = np.zeros_like(active)
    base[1,0] = [4.,2.]
    base[2,1] = [3.,6.]
    x,rand = stats.bootstrap(grouped,delta,active,base,['After','Fast'])
    np.testing.assert_allclose(rand[0],[.3,.3])
    assert x[0,0] == 2.
    # Identity active set must have exactly the same matched expectation.
    x,rand = stats.bootstrap(grouped,base.mean(1),np.ones_like(active),base,['After','Fast'])
    np.testing.assert_allclose(x,rand,atol=1.e-14)
    plan = dict(After=dict(present=dict(saved=.85),balanced=.80,over_random=[1,.05,1.5],
                           missing=dict(harmed=50)), Always=dict(present=dict(saved=1),
                           balanced=1,missing=dict(harmed=100)))
    limits = dict(present75=[1,.1],balanced70=[1,.1],harm=[1,.1],cost=[.001,0,.004])
    assert stats.decisions(plan,limits,.8)['verdict'] == 'success'
    assert stats.decisions(plan,limits,.8001)['verdict'] == 'negative'
    limits['cost'][2] = .005
    assert stats.decisions(plan,limits,.79)['verdict'] == 'inconclusive'
    plan['After']['missing']['harmed'] = 51
    assert stats.decisions(plan,limits,.79)['verdict'] == 'negative'


if __name__ == '__main__':
    checks()
    print('Input symmetry, thresholds, cost accounting, compact calls and random controls passed.')
