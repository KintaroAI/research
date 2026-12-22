import numpy as np

import surprise_train as model


def test_cold_start_and_private_mean():
    agent = model.Selector("Surprise")
    x,y = np.eye(2,4096)
    costs = np.ones((3,2),np.float32)
    assert agent.observe(x,costs)==(0,0,False)
    assert agent.observe(y,2*costs)==(1,1,False)
    np.testing.assert_array_equal(agent.counts,[1,1,0])
    np.testing.assert_array_equal(agent.means,[2,4,0])
    for _ in range(30):
        assert agent.observe(x,costs)==(0,0,False)
    assert agent.observe(x,4*costs)==(0,0,False)
    np.testing.assert_array_equal(agent.means,[2+6/32,4,0])
    assert agent.observe(x,4*costs)==(2,0,True)
    np.testing.assert_array_equal(agent.counts,[32,1,1])


def test_gate_thresholds():
    counts = np.array([32,32,0])
    means = np.array([1.,1.,0.])
    for value in (.5,3.):
        assert model.gate("Surprise",0,counts,means,np.array([value,1.,.2]))==(0,False)
    assert model.gate("Surprise",0,counts,means,np.array([4.,1.,.2]))==(1,True)
    assert model.gate("Near",0,counts,means,np.array([4.,1.,.2]))==(0,False)
    assert model.gate("Surprise",0,counts,means,np.array([4.,5.,.2]))==(2,True)
    # An inaccurate mature competitor cannot win even if better than the current choice.
    assert model.gate("Surprise",0,counts+32,means,np.array([4.,3.1,.2]))==(0,True)


def test_first_available_and_previous():
    a = np.diag([1.,1.,0.])
    n = np.array([1,1,0])
    x = np.array([[.67,.69,0],[.3,.4,.6]])
    assert model.near(a,n,x[0],0)==0
    assert model.near(a,n,x[1],0)==2
    np.testing.assert_array_equal(model.lookup(a,n,x),[1,2])
    np.testing.assert_array_equal(model.lookup(np.zeros_like(a),np.zeros_like(n),x),0)


def test_schedule():
    model.check_inputs()
    assert model.ENDS==(240000,336000,576000,696000,816000)
    assert len(model.PLAN)==1632
    assert len(model.SAVES)==46
