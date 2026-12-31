"""F539 CPU tests for visible likelihood and cooperative score controls."""
import numpy as np
import recsa_visible_stats as stats
import recsa_visible_loss as loss


def tests():
    stats.fixtures()
    bank = np.arange(4*8*48).reshape(4,8,48)
    query = np.arange(4*32).reshape(4,32)+101
    words = loss.join(bank,query)
    assert (words[:,:,24]==10000).all()
    np.testing.assert_array_equal(words[:,:,53:],np.broadcast_to(query[:,None,4:],(4,8,28)))
    np.testing.assert_array_equal(words[:,:,:24],bank[:,:,:24])
    np.testing.assert_array_equal(words[:,:,25:49],bank[:,:,24:])
    lp = np.full((4,8,28),-1.)
    lp[:,1,1:5] = 0.
    terms = loss.signal(lp)
    np.testing.assert_array_equal(terms,loss.signal(lp+34))
    raw = np.zeros((4,8))
    price = np.zeros_like(raw)
    price[:,2] = .5
    v = loss.propose(raw,price,terms,-terms)
    expected = dict(Raw=0,Key=2,Prior=2,Evidence=1,Combined=1,Exchanged=0,CombinedExchanged=2,
                    Alone=1,AloneExchanged=0)
    for k,index in expected.items():
        assert (v[k]==index).all()
    yes = np.arange(384)<200
    no = np.arange(384)<190
    d = stats.difference(yes,no)
    assert d['total'][0]==10 and d['early'][0]==d['later'][0]==5 and d['retained'][0]==190


if __name__=='__main__':
    assert __debug__
    tests()
    print('Visible scoring fixtures passed')
