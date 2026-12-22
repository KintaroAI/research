import numpy as np

from spread_run import assess, read, winner, write


def test_strict_threshold_and_direction():
    sums = np.eye(3)*np.array([[8,0,0]])
    counts = np.array([8,0,0])
    assert winner("Half",sums,counts,np.array([.50,.5,.5]))==0
    assert winner("High",sums,counts,np.array([.50,.5,.5]))==1
    assert winner("Spread",sums,counts,np.array([.75,.4,.2]))==1
    sums[0] *= .8
    assert winner("Spread",sums,counts,np.array([.75,.4,.2]))==0


def test_wait_for_eight_and_stop_when_full():
    slots = np.diag([7.,0.,0.])
    assert winner("Spread",slots,np.array([7,0,0]),np.array([.52,.4,.4]))==0
    assert winner("Spread",np.eye(3),np.ones(3),np.array([.02,.1,.1]))==1


def test_prefix_and_empty_slots():
    a = np.eye(3)[[0,0,1,2,1,0]]
    c,s = write("Spread",a,[2,4,6])
    np.testing.assert_array_equal(c,[0,0,1,2,1,0])
    np.testing.assert_array_equal(read(s,-np.eye(3))[0],0)
    np.testing.assert_array_equal(read(s,a)[1],c)
    _,past = write("Spread",a[:2],[2])
    np.testing.assert_array_equal(s[:1],past)


def test_mapping_and_wrong_runs():
    labels = np.repeat([1,2,0,1],[192,480,480,480])
    routes = {w:np.full((4,15),i) for i,w in enumerate(("A","D","Discs"))}
    row = assess(labels,routes,(0,1,2,3))
    assert row["passed"] and row["longest"]==0
    labels[191:194] = 0
    row = assess(labels,routes,(0,1,2,3))
    assert row["longest"]==3 and not row["passed"]
    assert row["correct"]==1629 and row["changes"]==[1,1,0,0]
