"""F548. Control membership, equivalent sets, schedules and limiting decisions."""
import numpy as np
from recsa_admitted_data import found,order
from recsa_admitted_result import verdicts


def tests():
    bank = np.tile(np.arange(17),(17,1))
    scores = np.tile(np.arange(17.,0.,-1),(17,1))
    scores[1,16] = scores[1,15]
    eligible,counts = found(bank,scores)
    np.testing.assert_array_equal(eligible,np.r_[0,2:16])
    assert counts==dict(found=16,ties=1,ambiguous=1,eligible=15)
    schedule = order(21831)
    assert schedule.shape==(3072,256) and np.ptp(np.bincount(schedule.ravel()))==1
    def evaluate(first=700,second=800,low=1,matched=3072,fold=-30,level=900,exact=30):
        delta = {k:{'Exact':[[exact,low],[exact,low]],'ForcedCombine':[[first,low],[second,low]]}
                 for k in ('Fold','Rare')}
        delta['Fold']['ForcedCombine'][0][0] = fold
        totals = {'Rare':dict(FoundCombine=[level,level],Exact=[1000,1000])}
        bad = {'Rare':dict(ForcedCombine=matched,FoundCombine=0)}
        return verdicts(delta,totals,bad)
    assert evaluate()['recovery']=='success'
    assert evaluate(low=0)['recovery']=='inconclusive'
    for p in (dict(first=699),dict(second=799),dict(fold=-31),dict(level=899),dict(matched=3071)):
        assert evaluate(**p)['recovery']=='negative'
    assert evaluate()['useful']['Fold']=='success'
    assert evaluate(low=0)['useful']['Rare']=='inconclusive'
    assert evaluate(exact=29)['useful']['Rare']=='negative'


if __name__=='__main__':
    assert __debug__
    tests()
    print('Membership, ties, example budget and acceptance controls passed')
