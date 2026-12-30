"""Retain raw F381 logits. The bound CPU audit changed those copies in place.

Keep the original decisions and gates. A second walk multiplies probabilities,
checking every cumulative log score while recording the untouched logits.
"""
from pathlib import Path
import sys

import numpy as np

import audit381


original_decisions = audit381.decisions


def decisions(matrix,width):
    expected,log = original_decisions(matrix,width)
    nodes = matrix.reshape(-1,7,2)
    row = np.arange(len(nodes))[:,None]
    at = np.zeros_like(row)
    mass = np.ones_like(row,dtype='f8')
    recorded = []
    for offset in (0,1,3):
        observed = nodes[row,offset+at]
        recorded.append(observed)
        exp = np.exp(observed.astype('f8'))
        p = (mass[...,None]*exp/exp.sum(-1,keepdims=True)).reshape(len(row),-1)
        branches = np.repeat(2*at,2,axis=1)+np.tile([0,1],at.shape[1])
        k = 1 if offset==3 else width
        select = np.sort(np.argsort(-p,axis=1,kind='stable')[:,:k],axis=1)
        at,mass = branches[row,select],p[row,select]
        i = sum(x.shape[1] for x in recorded[:-1])
        chunk = log.reshape(len(row),-1,2)[:,i:i+observed.shape[1]]
        np.testing.assert_allclose(np.log(p),chunk.reshape(p.shape),atol=1e-12,rtol=0.)
    np.testing.assert_array_equal(at.reshape(expected.shape),expected)
    return expected,np.concatenate(recorded,axis=1).reshape(log.shape)


def test():
    rng = np.random.default_rng(3811)
    matrix = rng.uniform(-20,20,size=(32,8,7,2)).astype('f4')
    matrix[0] = 8
    untouched = matrix.copy()
    for width in (1,2):
        place,records = decisions(matrix,width)
        np.testing.assert_array_equal(matrix,untouched)
        np.testing.assert_array_equal(records[:,:,0],matrix[:,:,0])
        np.testing.assert_array_equal(place[0],np.zeros(8))
        assert np.all(records[0]==8)
        if width==1:
            rows = np.indices(place.shape)
            for j,idx in enumerate((1+place//4,3+place//2),1):
                np.testing.assert_array_equal(records[:,:,j],matrix[rows[0],rows[1],idx])
        else:
            np.testing.assert_array_equal(records[:,:,:3],matrix[:,:,:3])


if __name__=='__main__':
    assert __debug__
    test()
    if sys.argv[1:]!=['test']:
        assert len(sys.argv)==5
        audit381.decisions = decisions
        try:
            audit381.audit(*map(Path,sys.argv[1:]))
        finally:
            audit381.decisions = original_decisions
