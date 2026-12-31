"""F584. Controlled reordering, no-call identities and inference thresholds."""
import numpy as np
from recsa_transfergate_data import blocks,START,H,eq,TRIPLE,NAMES
from recsa_transfergate_score import decision,results
from test_recsa_defer import tests as clock
from test_recsa_vspans import tests as votes


def tests():
    clock()
    votes()
    x=np.arange(1400000,dtype='i8')
    panels,phase=blocks(x,True)
    for i,j in enumerate(phase):
        t=START-16384+512*i+j
        m=H+j
        eq(panels['Interrupted'][i,m-4224:m-4096],np.arange(t-128,t))
        eq(panels['Interrupted'][i,m-4096:m],np.arange(t-4224,t-128))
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
    print('F584 paired transpositions and clock eligibility passed')


if __name__=='__main__':
    tests()
