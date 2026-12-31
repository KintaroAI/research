"""F498. Verify KL orientation, strict ordering and decision aggregation on synthetic cases."""
import numpy as np
import torch

import fidelity_prices as p
import fidelity_scores as s

eq = np.testing.assert_array_equal


def probability():
    # The first teacher predicts the wrong token. Matching it raises actual loss.
    dense = torch.tensor([[4.,-2.,-1.],[3.,3.,-4.],[0.,0.,0.],[0.,1.,-10.]])
    alt = torch.tensor([[0.,4.,0.],[3.,3.,-4.],[1.,0.,1.],[1.,1.,1.]])
    actual = torch.tensor([1,1,2,2])
    logp, logq, kl, bits = p.compare(dense,alt,actual)
    assert p.cpu_check(dense,alt,actual) < 1.e-12
    assert kl[0] > 0 and bits[0] < -logp[0,1]/p.LOG2
    assert kl[1] == 0 and alt[1].argmax() == 0
    assert abs(kl[3]-p.compare(alt,dense,actual)[2][3]) > 1.
    assert abs(bits[3].item()-np.log2(3)) < 1.e-12
    np.testing.assert_allclose(logq.exp().sum(1),np.ones(4),atol=1.e-12)
    eq(p.compare(dense,dense,actual)[2].numpy(),np.zeros(4))


def ordering():
    test = list(s.METHODS)
    values = {name:np.full(8,i,dtype='f8') for i,name in enumerate(test)}
    boot = np.arange(8)[None,:].repeat(100,axis=0)
    good, hits = s.compare(test,values,boot)
    assert good['pairs'] == [10,10.,10.] and good['decision'] == 'success' and hits.min() == 10
    # Best reversed, only one pair lost. Agreement on many pairs is insufficient.
    first,second,*rest = test
    assert s.compare([second,first,*rest],values,boot)[0]['decision'] == 'negative'
    values[second] = values[first]
    bad,_ = s.compare(test,values,boot)
    assert bad['pairs'] == [9,9.,9.] and bad['misses'] == [[first,second]] and not bad['best']
    values = {name:np.r_[i*10.,np.full(7,-i)] for i,name in enumerate(test)}
    draws = np.vstack([boot,np.ones((5,8),dtype=int)])
    uncertain,_ = s.compare(test,values,draws)
    assert uncertain['pairs'] == [10,0.,10.] and uncertain['decision'] == 'inconclusive'
    assert s.stronger('success','negative',[2,1.,4.]) == 'success'
    assert s.stronger('success','negative',[2,0.,4.]) == 'inconclusive'
    assert s.stronger('success','success',[2,1.,4.]) == 'negative'


def controls():
    counts = s.work(1)
    assert counts['forecasts'] == 6 and counts['positions'] == 6*4096
    assert counts['head_queries'] == 6*4096*16 and counts['vocabulary_logits'] == 6*4096*10000
    assert counts['divergences'] == 5*4096
    assert s.guard([0.,0.,.02],[0.,0.,.001]) == 'inconclusive'
    assert s.guard([.02,0.,.02],[0.,0.,.001]) == 'negative'
    assert s.guard([0.,0.,.019],[0.,0.,.005]) == 'inconclusive'
    assert s.guard([0.,0.,.019],[0.,0.,.0049]) == 'success'


def fixtures():
    size = (6,8,4096)
    rank = np.arange(6)[:,None,None]
    kl = np.broadcast_to(rank/1000.,size).copy()
    # Matching the KL ordering reverses the prediction ordering on most positions.
    observed = 1.-kl
    observed[:,:,-1024:] = 1.+kl[:,:,-1024:]
    target = np.zeros(size[1:],dtype='i2')
    choice = np.zeros(size,dtype='i2')
    choice[0,0,0] = 1
    choice[1,0,1:3] = 2
    return dict(bits=observed, kl=kl, target=target, choice=choice)


def aggregate():
    data = fixtures()
    orders = s.freeze(data,list(s.METHODS))
    assert orders['complete']['orders']['loss'] == list(reversed(s.METHODS))
    assert orders['tail']['orders']['loss'] == list(s.METHODS)
    stats = s.assess(orders,data,100)
    assert stats['decision']['stronger'] == 'success'
    test = stats['report']['complete']['tests']['head']
    assert test['extra'] == [10,10.,10.]
    row = stats['report']['complete']['table']['Local']
    assert row['switches'] == 3 and row['lost'] == 2 and row['improved'] == 1
    assert stats['report']['tail']['tests']['head']['stronger'] == 'negative'
    assert len(stats['report']['complete']['costs']) == 10


def tests():
    probability()
    ordering()
    controls()
    aggregate()


if __name__ == '__main__':
    tests()
    print('Full-distribution scores, wrong teacher, ties, paired decisions and counts passed.')
