"""F396. Check the preservation screen and losses versus repairs."""
import numpy as np
import stableforecast_loss as task


if __name__=='__main__':
    assert __debug__
    task.controls()
    a=dict(ids=np.zeros((4,2)),original=np.eye(4,2),old=np.eye(4,2)[::-1],new=np.zeros((4,2)))
    v=task.recovery(a)
    assert v['old']==dict(exact=2,lost=2,repaired=2,token=.75)
    assert v['new']==dict(exact=4,lost=0,repaired=2,token=1.)
    print('Thresholds, changed records and repair counts passed')
