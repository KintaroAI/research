import numpy as np

import journey_route as J


def router():
    counts = np.full(4,100,np.int64)
    sums = np.eye(4,dtype=np.float32)*90
    return J.Router((sums,counts,np.array([0,100,100,100]),np.array([3,0,1,2],np.uint8),
                     np.full(31,J.R.REFUSE,np.uint8)))


def test_recruitment_signature_is_counted_exactly_once(monkeypatch):
    r = router()
    def propose(s,c,h,x,f,p):
        return (J.R.REFUSE if len(c)==4 else 4,1.,.5,False)
    monkeypatch.setattr(J,"proposal",propose)
    x = np.eye(4)[2]
    for _ in range(31):
        assert r.observe(x,True).held
    decision = r.observe(x,True)
    assert decision.split and r.parent==1 and r.counts[-1]==1 and decision.writes==3
    assert r.candidate is None and r.blocks.age==1
    for _ in range(62):
        assert not r.observe(x,True).promoted
    assert r.counts[-1]==1
    assert r.observe(x,True).promoted
    assert r.high[-1]==r.counts[-1]==32
    np.testing.assert_array_equal(r.sums[-1],32*x)
    for _ in range(32):
        r.observe(x,True)
    assert r.high[-1]==r.counts[-1]==64


def test_interrupted_first_sum_does_not_shorten_the_next_block(monkeypatch):
    r = router()
    choices = iter([J.R.REFUSE]*33+[4]*95)
    monkeypatch.setattr(J,"proposal",lambda *args:(next(choices),1.,.5,False))
    x = np.eye(4)[2]
    for _ in range(33):
        r.observe(x,True)
    assert r.counts[-1]==1 and r.blocks.age==0
    for _ in range(95):
        last = r.observe(x,True)
    assert last.promoted and r.high[-1]==r.counts[-1]==33


def test_shuffles_dont_accumulate_across_breaks(monkeypatch):
    r = router()
    monkeypatch.setattr(J,"proposal",lambda *args:(J.R.REFUSE,.0,.5,False))
    x = np.eye(4)[3]
    for _ in range(31):
        r.observe(x,True)
    r.observe(x,False)
    assert not r.candidate.length and not r.candidate.buffer.any()
    for i in range(32):
        step = r.observe(np.eye(4)[1+i%2],True)
    assert step.rejected and not step.split and r.candidate.length==0
    assert r.parent==-1 and r.blocks is None
