"""Decisions, repair counts and paired contrasts for F403."""
import numpy as np
import generation_probe as task

if __name__=='__main__':
    assert __debug__
    task.controls()
    a={'ids':np.zeros((10,2))}
    start={}
    for i,k in enumerate(task.WRITES):
        a[k]=np.zeros_like(a['ids'])
        a[k][:i]=1
        start[k]=np.zeros_like(a['ids'])
        start[k][8:]=1
    result,hit=task.measure(a,start)
    for i,k in enumerate(task.WRITES):
        assert result[k]['lost']==i and result[k]['repaired']==2
        assert result[k]['delta']['mean']==(2-i)/10
        assert task.changes(hit[k],hit[k])['ci95']==[0,0]
    print('Three-generation thresholds and lost and repaired records passed')
