"""F589. Controlled reordering, no-call identities and inference thresholds."""
import numpy as np
from recsa_topicjoin_data import blocks,shift,choose,START,H,eq,TRIPLE,NAMES
from recsa_topicjoin_score import decision,results
from test_recsa_defer import tests as clock
from test_recsa_vspans import tests as votes


def tests():
    clock()
    votes()
    x=np.arange(1400000,dtype='i8')
    synthetic=np.zeros(START+512*800,dtype='i8')
    synthetic[START-1::16]=1
    synthetic[START::16]=2
    layout=choose(synthetic,[b'w',b'.',b' A'])
    eq(layout[:,1]%16,0)
    eq(layout[:,2],128)
    dirty=synthetic.copy()
    dirty[START+256::512]=2311
    clean=choose(dirty,[b'w',b'.',b' A']+[b'']*2309)
    for c,p,w in clean:
        assert 2311 not in dirty[c+p-w:c+p+128]
    moved=shift(dirty,[b'w',b'.',b' A']+[b'']*2309,clean[1:])
    assert np.all(moved[:,3]>0)
    layout=np.c_[layout,np.full(len(layout),31)]
    layout[:32,2]=np.arange(96,160,2)
    panels,phase,center,width=blocks(x,layout[:32])
    for i,j in enumerate(phase):
        t=center[i]+j
        w=width[i]
        m=H+j
        eq(panels['Interrupted'][i,m-4096-w:m-4096],np.arange(t-w,t))
        eq(panels['Interrupted'][i,m-4096:m],np.arange(t-4096-w-31,t-w-31))
        for y in panels.values():
            eq(y[i,m:m+128],np.arange(t,t+128))
    rows={}
    for k in TRIPLE:
        r=rows[k]={'Anchor':np.ones(64)}
        for key in NAMES:
            r[key]=np.ones(64)
            r[key+'Calls']=np.full(64,12 if key=='Original' else 1)
    for key in ('Detect','Original','Four'):
        rows['Interrupted'][key]*=.98
    ci=results(rows)['Four']['ci']
    assert decision(ci)==('success','success')
    for k in ('gain','specific'):
        assert decision(ci|{k:[.004,.003,.01]})[0]=='negative'
        assert decision(ci|{k:[.005,0,.01]})[0]=='inconclusive'
    for k in ('margin','intact','budget'):
        assert decision(ci|{k:[-.003,-.01,.01]})[1]=='negative'
        assert decision(ci|{k:[.003,-.01,.01]})[1]=='inconclusive'
    print('F589 paired transpositions and clock eligibility passed')


if __name__=='__main__':
    tests()
