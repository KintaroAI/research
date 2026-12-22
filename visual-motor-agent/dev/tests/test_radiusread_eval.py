import numpy as np

from radiusread_eval import fallback


def choose(mass,age=40,low=True):
    counts = np.array([age,int(low),0,0])
    high = np.array([age,0,0,0])
    mapping = np.array([2,1 if low else 255,255,255],np.uint8)
    x = np.array([.45,.50,.74,.75,.76,.90])
    queries = np.column_stack([x,np.zeros_like(x),np.sqrt(1-x*x)])
    sums = np.zeros((4,3),np.float32)
    sums[0,0],sums[1,1] = mass,int(low)
    result = fallback(sums,counts,high,mapping,queries)
    np.testing.assert_array_equal(mapping,[2,1 if low else 255,255,255])
    return result


def test_below_but_not_at_cutoff():
    np.testing.assert_array_equal(choose(32),[1,1,1,2,2,2])
    np.testing.assert_array_equal(choose(8),[1,2,2,2,2,2])
    np.testing.assert_array_equal(choose(30,31),[1,2,2,2,2,2])


def test_no_familiar_slot_and_empty_opening():
    np.testing.assert_array_equal(choose(32,low=False),[2]*6)
    empty = np.zeros(4,int)
    slots = fallback(np.zeros((4,3)),empty,empty,np.full(4,255,np.uint8),np.eye(3))
    np.testing.assert_array_equal(slots,np.zeros(3,np.uint8))
