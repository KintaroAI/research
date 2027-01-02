"""F650. Offline source-token interventions, fixed once per unique address.

Only predicted and original eight-token records enter these functions. Both
ownership questions see the same row. Never exchange a spaced and an unspaced ID.
"""
import numpy as np

N = 384
ACTORS = (0,6)
DIRECTION = (1,5)
RESTORE = {"Actors":ACTORS, "First":(0,), "Second":(6,), "Verb":(1,), "Prep":(5,),
           "Direction":DIRECTION, "Both":ACTORS+DIRECTION}
ARMS = ("Open","Text",*RESTORE,"Reverse","Disjoint","Flip")


def _check(condition,where):
    if not condition:
        raise ValueError(where)


def _tokens(x):
    _check(isinstance(x,np.ndarray) and x.dtype==np.int64 and x.shape==(N,8)
           and x.min()>=0,"expected 384 eight-token rows of nonnegative int64 IDs")


def donors(truth):
    """Addresses in F627 order, grouped by actor order then transfer direction."""
    _tokens(truth)
    index = np.arange(N,dtype=np.int64)
    reverse,flip = index^2,index^1
    _check(np.array_equal(truth[:,[1,2,3,4,5,7]],truth[reverse][:,[1,2,3,4,5,7]]) and
           np.array_equal(truth[:,[0,2,3,4,6,7]],truth[flip][:,[0,2,3,4,6,7]]),
           "changed nonintervention tokens across source pairs")
    verb,prep = truth[:,1],truth[:,5]
    _check(len(set(verb))==len(set(prep))==2 and
           np.all(verb!=verb[flip]) and np.all(prep!=prep[flip]) and
           len(set(zip(verb,prep)))==2,"inconsistent direction tokens")

    # Infer a common identity space from opposite-order records. Column six
    # includes a leading space, so a raw cross-column comparison is invalid.
    first,second = truth[:,0],truth[reverse,0]
    spaced = truth[:,6]
    _check(np.all(first!=second) and
           len(set(first))==len(set(spaced))==len(set(zip(second,spaced))),
           "actor reversal or spacing")
    pairs = [frozenset((x,y)) for x,y in zip(first,second)]
    disjoint = np.empty_like(index)
    for i,pair in enumerate(pairs):
        for offset in range(1,N):
            j = (i+offset)%N
            if verb[j]==verb[i] and pair.isdisjoint(pairs[j]):
                disjoint[i] = j
                break
        else:
            raise ValueError(("no same-verb disjoint pair",i))
    return dict(Reverse=reverse,Disjoint=disjoint,Flip=flip)


def banks(predicted,truth):
    """Return independent arrays for the unaltered, oracle and damaged inputs."""
    _tokens(predicted)
    address = donors(truth)
    result = dict(Open=predicted.copy(),Text=truth.copy())
    for arm,columns in RESTORE.items():
        repaired = result[arm] = predicted.copy()
        repaired[:,columns] = truth[:,columns]
    for arm in ("Reverse","Disjoint"):
        damaged = result[arm] = predicted.copy()
        damaged[:,ACTORS] = truth[address[arm]][:,ACTORS]
    flipped = result["Flip"] = result["Actors"].copy()
    flipped[:,DIRECTION] = truth[address["Flip"]][:,DIRECTION]
    return result
