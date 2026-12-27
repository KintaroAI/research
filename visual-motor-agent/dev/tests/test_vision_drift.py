"""Small CPU guards for the frozen vision compatibility screen."""
import numpy as np
import pytest
import torch

import cross_data
import vision_drift as v
import vision_drift_score as score
import vision_drift_verify as audit
import wm_measures
import twins


class Eye:
    def codes(self, x):
        return x.reshape(len(x), -1, 4, 64, 64).float().mean((2,3,4))[...,None,None,None].expand(-1,-1,64,4,4)/255


class Hand:
    def paint(self, z):
        return z[...,0,0,0].repeat_interleave(4,dim=1)[:,:,None,None].expand(-1,-1,64,64)


class Predict:
    def ahead_block(self, z):
        assert z.size(1) == 6
        return z[:, :2]


def test_open_only():
    assert v.PROBES == (1001,3001,3002,3003)
    assert tuple(v.cross_discs.OPEN) == tuple(cross_data.S.OPEN) == v.PROBES
    assert v.ARMS == audit.wiring()
    assert v.ARMS["Encoder500"] == (500,0)
    assert v.ARMS["Decoder20000"] == (0,20000)
    assert len(v.ARMS) == 10
    assert v.endpoint("A") == 6 and v.endpoint("Discs") == 7
    np.testing.assert_array_equal(v.examples("A"), [0,32,64,96])
    np.testing.assert_array_equal(v.examples("Discs"), [0,256,512,768])


def test_prediction_source_and_residual():
    history = np.broadcast_to(np.arange(24, dtype=np.uint8)[None,:,None,None], (2,24,64,64)).copy()
    future = np.full((2,8,64,64), 200, dtype=np.uint8)
    a = v.outputs(Eye(), Predict(), history, future, "cpu")
    b = v.outputs(Eye(), Predict(), history, 255-future, "cpu")
    for k in ("still", "forecast"):
        np.testing.assert_array_equal(v.decode(Hand(),a[k]), v.decode(Hand(),b[k]))
    np.testing.assert_array_equal(v.decode(Hand(),a["forecast"])[0,:,0,0], [23]*4+[27]*4)
    assert np.all(v.decode(Hand(),a["optical"]) == 200)
    assert np.all(v.decode(Hand(),b["optical"]) == 55)
    assert np.all(v.decode(Hand(),a["still"]) == 22)
    with pytest.raises(ValueError):
        v.outputs(Eye(), Predict(), history[:, :-1], future, "cpu")


def test_letter_alignment_and_pixel_guard():
    data = cross_data.exam("A")
    right = cross_data.render(data["future"][:,:,6]).reshape(-1,64,64)
    old = cross_data.render(data["history"][:,:,-1]).reshape(-1,64,64)
    assert score.letters(right)["hit"].all()
    assert not score.letters(old)["hit"].any()
    ref = right.copy()
    ref[0,0,0] ^= 1
    assert v.parity("A", right, ref)["max_difference"] == 1
    ref[0,0,0] ^= 128
    with pytest.raises(ValueError):
        v.parity("A", right, ref)


def test_counts_and_criteria():
    before = np.array([True,False,True,False]).repeat(512).reshape(1024,2)
    after = np.array([True,True,False,False]).repeat(512).reshape(1024,2)
    flags = dict(hit=after, poison=after, centre=after, missing=~after, poison_missing=~after,
                 area=after.astype(float))
    row = score.metrics(flags,before)
    assert row["paired"] == dict(both=512,gained=512,lost=512,neither=512)
    assert row["area_mean"] == .5
    original = {k:dict(n=100,hits=90) for k in ("forecast","optical")}
    def result(a,b):
        return score.comparison(original, dict(forecast=dict(hits=a),optical=dict(hits=b)))
    assert result(80,88)["separated"]
    assert not result(81,88)["substantial"]
    assert not result(80,87)["recognition_preserved"]
    assert result(79,91)["separated"]


@pytest.mark.parametrize("kind",["food","poison"])
def test_integer_detector(kind):
    rng = np.random.default_rng(482)
    base = rng.integers(0,200,(8,64,64),dtype=np.uint8)
    images = rng.integers(0,256,base.shape,dtype=np.uint8)
    pos = rng.uniform(0,64,(8,2))
    pos[0] = (0.,63.)
    y,x = np.indices((64,64))+.5
    d = np.hypot((x-pos[:,0,None,None]+32)%64-32,(y-pos[:,1,None,None]+32)%64-32)
    allowed = (x+y)%2 == 0 if kind=="poison" else np.ones((64,64),bool)
    th = dict(kind=kind, shape=d <= 3, paintable=allowed, paint=225., B=base, ok=np.ones(8,bool),
              wrap=True, axis="xy", pos=pos, rad=np.full(8,3.))
    shifts, gain = wm_measures.locate(images,th)
    signals = audit.direct(images,th)
    np.testing.assert_array_equal(signals["poison" if kind=="poison" else "hit"],
                                  (gain > 0) & (np.hypot(*shifts.T) <= 2))
    if kind=="food":
        d, found, area = twins.centre(images,th)
        np.testing.assert_array_equal(signals["centre"], found & (d<=2))
        np.testing.assert_array_equal(signals["area"], area)
