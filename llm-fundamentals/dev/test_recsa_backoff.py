"""F570. Check boundaries and pre-update counts without touching reporting results."""
import numpy as np
from recsa_echo_index import compile_cpp,recall
from recsa_backoff_data import counts,categories,build
from recsa_backoff_score import draw,verdict
from audit570 import eq,near,reconstruct,annotate


def tests():
    lib=compile_cpp()
    rng=np.random.default_rng(570)
    for h in (1,2,8,64):
        for size in (1,2,5,300):
            x=rng.integers(size,size=500,dtype='u2')
            c=counts(x,80,420,h)
            eq(c,reconstruct(x,80,420,h))
            x[199:]+=1
            eq(c[:119],counts(x,80,420,h)[:119])
    pieces=[b'\n',b'KING',b':',b' Hello',b'?',b' wo',b'rld',b'CAT',b' dog']
    y=np.array([0,1,2,0,3,4,5,6,0,7,8,0])
    label=categories(y,1,10,pieces,True)
    eq(label,[1,1,2,3,2,4,4,2,3,3])
    eq(label,annotate(y,1,10,pieces,True))
    ids=np.tile(np.arange(8,dtype='u2'),5000)
    n=4096
    rows=build(lib,ids,32768,np.full(n,5.),recall(lib,ids,32768,n,16384),pieces,False)
    assert rows['Phrases'].mean()<rows['Previous'].mean()<rows['Base'].mean()
    assert rows['Blend'].sum()-min(rows[k].sum() for k in ('CountsPlus','Phrases'))<1.00001
    near(draw(np.ones(64*512),np.array([[13],[23]])),32768.)
    for cutoff in (.001,.05):
        for k in ('Previous','Broken'):
            t={k:cutoff}
            assert verdict({k:[cutoff]*3},t)=='success'
            assert verdict({k:[0]*3},t)=='negative'
            assert verdict({k:[cutoff,-1,1]},t)=='inconclusive'
    print('F570 conditional counts, timing, annotation, controls and bounds passed')


if __name__=='__main__':
    tests()
