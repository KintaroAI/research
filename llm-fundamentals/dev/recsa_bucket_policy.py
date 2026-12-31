"""F587. Hard prefix budgets on a sequence of permission and request bits."""
import numpy as np

ARMS = ('Bucket','Single','Blind','Detect')
PERIODS = (16,2,1)
eq = np.testing.assert_array_equal


def limited(permissions,requests,capacity):
    """Exact integer accounting in quarter-call units, zero credit on entry."""
    assert permissions.shape==requests.shape and permissions.ndim==2
    assert not np.any(requests&~permissions)
    issued = np.zeros(permissions.size,dtype=bool)
    wants = requests.ravel()
    credit = 0
    for i in np.flatnonzero(permissions):
        credit = min(capacity*4,credit+1)
        if credit>=4 and wants[i]:
            credit -= 4
            issued[i] = True
    return issued.reshape(permissions.shape)


def apply(permissions,requests):
    """One offset of one workload. No label, time to next return or source indicator."""
    count = np.cumsum(permissions.ravel(),dtype=np.int64).reshape(permissions.shape)
    blind = permissions&(count%4==0)
    return dict(Bucket=limited(permissions,requests,8),Single=limited(permissions,requests,1),
                Blind=blind,Detect=requests.copy())


def prefix(call,available):
    # The first dimension enumerates independent streams with their own zero balance.
    assert call.shape==available.shape and call.ndim==3 and not np.any(call&~available)
    slack = available.astype(np.int32)-4*call.astype(np.int32)
    return bool((slack.reshape(len(call),-1).cumsum(1)>=0).all())


def workload(n,main,other):
    """Job assignment takes place outside the policy and is fixed before use."""
    assert n in PERIODS
    active = np.arange(len(main['OriginalCalls']))%n==np.arange(n)[:,None]
    def inputs(name):
        return np.where(active[:,:,None],main[name],other[name])
    permit = inputs('OriginalCalls')
    demand = inputs('DetectCalls')
    decisions = [apply(a,b) for a,b in zip(permit,demand,strict=True)]
    masks = {k:np.stack([r[k] for r in decisions]) for k in ARMS}
    assert all(prefix(masks[k],permit) for k in ARMS[:3])
    return permit,masks


def returns(mask):
    # For job i the one substituted run has offset i mod n.
    idx = np.arange(mask.shape[1])
    return mask[idx%len(mask),idx]


def crop(prices,phase):
    return np.take_along_axis(prices,phase[:,None]+np.arange(128),axis=1)


def decision(ci,valid):
    required = ('gain','specific')
    if (not valid or min(ci[k][0] for k in required)<.005 or
            ci['reference'][0]<=0 or ci['margin'][0]<0):
        return 'negative'
    if min(ci[k][1] for k in (*required,'reference'))<=0 or ci['margin'][1]<0:
        return 'inconclusive'
    return 'success'


def intervals(delta,missing,reference):
    n = len(reference)
    assert n%64==0
    draws = np.random.default_rng(5792).integers(n,size=(5000,n//64),dtype='i4')
    def estimate(values):
        total = np.r_[0.,values,values[:63]].cumsum()
        windows = (total[64:]-total[:-64])/64
        return [float(values.mean()),*np.percentile(windows[draws].mean(1),[2.5,97.5]).tolist()]
    net = delta-missing
    return {k:estimate(v) for k,v in dict(gain=delta,removed=missing,specific=net,
                                         reference=reference,margin=net-.8*reference).items()}
