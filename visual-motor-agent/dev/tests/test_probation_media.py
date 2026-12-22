"""Check active choices, committed keys and mixed-window cost displays."""
from types import SimpleNamespace

import numpy as np
from PIL import ImageColor

import probation_media as M


def test_abandoned_attempt_has_first_use_but_no_key():
    chosen = np.array([0,1,0,1,1,2])
    request = np.array([True,True,False,True,True,True])
    held = np.array([False,True,False,True,False,True])
    first,committed = M.timing(chosen,request,held)
    np.testing.assert_array_equal(first,[38,39,43])
    np.testing.assert_array_equal(committed,[38,42,-1])


def test_fallback_requests_do_not_commit_the_slot_that_served_them():
    chosen = np.array([0,0,0,1])
    request = np.ones(4,bool)
    held = np.array([False,True,True,False])
    first,committed = M.timing(chosen,request,held)
    np.testing.assert_array_equal(first,[38,41,-1])
    np.testing.assert_array_equal(committed,first)


def fixture():
    held = np.zeros((3,33),bool)
    held[:,1:32] = True
    held[1,24:] = False
    rows = [dict(committed=[38,int(38+n),-1]) for n in (32,24,32)]
    return SimpleNamespace(held=held,rows=rows,count=np.array([M.streaks(x) for x in held]),
                           request=np.ones_like(held),title="A first",start=0,
                           truth=np.zeros(33,int),frames=np.zeros((71,64,64),np.uint8),
                           pure=np.zeros(33,bool),chosen=np.tile([[0],[0],[1]],(1,33)),
                           assigned=np.tile([[2],[2],[0]],(1,33)))


def test_decision_and_commit_status_tick_by_tick():
    data = fixture()
    assert M.state(data,0,14)[0]=="Wait  14/32"
    assert M.state(data,1,14)[0]=="Wait  14/24"
    assert M.state(data,2,31)[0]=="Try  31/32"
    assert M.state(data,2,32)[0]=="Commit"
    np.testing.assert_array_equal(M.state(data,2,31)[1],[True,False,False])
    np.testing.assert_array_equal(M.state(data,2,32)[1],[True,True,False])


def test_proposed_square_shown_before_commit_line():
    data = fixture()
    before,after = (M.live(data,t,"First letter change").image for t in (69,70))
    for im in (before,after):
        assert im.getpixel((2*498,2*245))==ImageColor.getrgb(M.INK)
    assert before.getpixel((2*512,2*281))!=ImageColor.getrgb(M.GOOD)
    assert after.getpixel((2*512,2*281))==ImageColor.getrgb(M.GOOD)


def test_mixed_count_is_off_diagonal_and_wait_is_distinct_from_trial():
    row = dict(mixed=[[11,7,0],[0,2,0],[0,2,7]],first=[38,39,2504],committed=[38,70,2535],
               held=62,abandoned=2,false_recovery=3)
    assert M.activity(row,True)==("39","70","2,504","2,535","0","62","2","9","3")
    assert M.activity(row,False)[4:6]==("62","0")
