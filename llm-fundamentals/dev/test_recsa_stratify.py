"""F518. Validate an exact expected win count by exhausting all six toy assignments."""
from itertools import permutations
from fractions import Fraction
import numpy as np
from recsa_stratify import expect,assignments,win,judge


def fixtures():
    h = np.array([[0,1],[1,0],[0,0]],dtype=bool)
    x = np.array([[1,0],[0,0],[1,1]])
    y = np.array([[0,0],[1,1],[1,1]])
    outcomes = [int(np.where(h[list(i)],y,x).sum()) for i in permutations(range(3))]
    assert Fraction(sum(outcomes),6)==sum(expect(x[:,j],y[:,j],h[:,j]) for j in range(2))
    s = np.array([0,2,1,1,2,1])
    draws = assignments(s,80)
    assert len(np.unique(draws,axis=0))>2 and (draws[:,0]==0).all()
    assert judge(5,.049)=='success' and judge(5,.05)=='inconclusive'
    assert judge(4.99,.001)=='negative'
    assert not win(np.zeros((1,2,2))).any()


if __name__=='__main__':
    fixtures()
    print('Exact toy expectation, assignments, ties and boundaries passed')
