"""F408. Test boundary decisions and direct-access byte accounting."""
import numpy as np
import payload_probe as task

if __name__=='__main__':
    assert __debug__
    task.controls()
    a=dict(stream=np.zeros(10010),offset=np.array([10000,10004]),Exact=np.eye(2),Root=np.eye(2))
    stats=task.storage(a,[np.arange(2)])
    z=stats['banks'][0]
    assert stats['intact']==2 and z['average']==5009 and z['largest']==10
    assert task.interval(np.ones(11))==dict(mean=1.,ci=[1.,1.])
    print('Verified payload costs, paired resamples and threshold decisions')
