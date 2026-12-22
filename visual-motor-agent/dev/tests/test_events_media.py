"""Task 00301. The second pass must use the forecast, never the true next board."""
from types import SimpleNamespace

import numpy as np

import events_media as M


def case():
    board = np.ones((64,64),np.uint8)
    steps = np.arange(1,9,dtype=np.uint8)[:,None,None]*board
    return SimpleNamespace(current=4*board,observed=steps[:4],truth=100+steps,detected=True,
        jumps=np.array([0,1,1,1,1,1,2,2]),choices=np.array([0,0,1,1,0]),
        frames=np.stack([steps+j*10 for j in range(1,6)]))


def test_reuses_first_prediction_as_the_newest_image():
    row = case()
    first,second = M.windows(row)
    assert [im[0,0] for im in first]==[1,2,3,4,42]
    assert [im[0,0] for im in second]==[2,3,4,42,47]
    before = M.feedback(row).image.tobytes()
    row.truth[:] = 0
    assert before==M.feedback(row).image.tobytes()


def test_five_methods_and_truth_share_the_same_horizon():
    views = {(5,3,w):case() for w in ("A","D")}
    for h in (1,2,7,8):
        image = M.stage(views,5,3,h).image
        for y in (175,314):
            values = [image.getpixel((2*x,2*y))[0] for x in M.X]
            assert values==[4,10+h,20+h,30+h,40+h,50+h,100+h]


def test_summary_uses_two_change_positions_only():
    joint = dict(total=9531,correct=5721,by_age=[1907,1907,1907,0,0],denominators=[1907]*3+[1905]*2)
    scores = {k:dict(mean=0,joint=joint) for k in "579"}
    scores.update(Stream=dict(misses=10,informed=[0]*7),Discs={k:dict(held=.5) for k in ("food","poison")})
    assert M.row_values(scores)[2]=="0.00%"
    joint["by_age"][3:] = [1905,1905]
    assert M.row_values(scores)[2]=="100.00%"
