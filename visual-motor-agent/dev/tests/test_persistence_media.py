"""Task 00292. Timing, paired costs and video reveal boundaries."""
from types import SimpleNamespace

import numpy as np

import persistence_media as M


def replay():
    truth = np.array([[0,0,0,1,1,1,1]])
    route = np.broadcast_to(truth,(1,len(M.ARMS),7)).copy()
    route[0,1,2] = 1
    route[0,:,3:5] = 0
    route[0,0,5] = 0
    short = route*0
    short[:,:,3:] = 1
    data = SimpleNamespace(truth=truth,route=route,short=short,count=short*4,
                           index=truth*0,right=truth*0+1,rapid=truth.astype(bool),
                           noise=np.array([[True,True,False,False,False,False,False]]),
                           duration=np.arange(1,8)[None])
    return data


def test_real_frame_clock_and_paired_costs():
    d = replay()
    c = M.costs(d)
    assert M.choose(d) == (0,[0,3])
    assert (c.errors[0,0],c.errors[0,1],c.errors[0,M.ADAPT]) == (48,48,32)
    assert (c.slow[1],c.fast[1],c.time[1],c.beaten[1]) == (16,32,12,1)
    frames,x = M.clock(d,0)
    assert frames.tolist() == [0,1,3,6,10,15,21,28]
    np.testing.assert_allclose(np.diff(x),763*d.duration[0]/28)


def test_video_only_reveals_feedback_after_prediction():
    d = replay()
    paths = np.array([55,62],np.uint8)[:,None,None,None]*np.ones((2,1,64,64),np.uint8)
    for reveal in (False,True):
        image = M.event(d,0,(paths,paths+20),0,0,reveal).image
        for j,value in enumerate((55,62,82,75)):
            left = 2*(137+229*j)-144
            crop = image.crop((left,378,left+288,666))
            assert bool((np.asarray(crop) == value).all()) == (j<2 or reveal)
