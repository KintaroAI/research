"""Check chronology and the distinction between raw choices and scoring labels."""
from types import SimpleNamespace

import numpy as np
from PIL import ImageColor

import unbroken_media as M


def test_rotation_keeps_first_complete_window_and_mixed_31():
    raw = dict(labels=np.repeat([2,0],[45,55]),pace=np.arange(100))
    labels,pace,pure = M.ordered(raw,45)
    np.testing.assert_array_equal(labels,np.repeat([0,2],[55,45]))
    assert (pace[37],pace[-1])==(82,44)
    ticks = np.arange(38,101)
    np.testing.assert_array_equal(ticks[~pure],np.arange(56,87))


def test_mapping_inverts_world_to_slot_without_changing_chosen():
    chosen = np.tile(np.arange(3,dtype=np.uint8),(4,1))
    rows = {m:dict(mapping=[1,2,0]) for m in M.POLICIES}
    rows["Radius"]["mapping"] = [0,1,2]
    scored = M.destinations(rows,chosen)
    np.testing.assert_array_equal(scored[0],np.arange(3))
    np.testing.assert_array_equal(scored[1:],np.tile([2,0,1],(3,1)))
    np.testing.assert_array_equal(chosen,np.tile(np.arange(3),(4,1)))


def test_mixed_recovery_and_pure_counts_are_separate():
    example = dict(first=[38,101,-1],pure=[[3,0,0],[0,1,1],[0,0,5]],longest=1,changes=23,
                   open=[4,6,5],lags=[0,31,32,-1,100,101],pace=[[0,31],[32,-1],[100,101]])
    ticks = np.arange(38,3200)
    truth = np.zeros_like(ticks)
    choices = np.isin(ticks,[2998,2999,3000,3001])
    data = SimpleNamespace(rows={"Radius":example},pure=ticks!=2998,assigned=[choices],
                           truth=truth,sizes=[5,10,8])
    assert M.metrics(data,0,False)==("100.00","50.00","100.00","1","23","2/6","4/6","60.00")
    assert M.metrics(data,0,True)==("38","101","—","2","1","2/2","0/2","0/2")


def test_replay_has_raw_slot_squares_and_remapped_color():
    frames = np.zeros((100,64,64),np.uint8)
    frames[82] = 210
    data = SimpleNamespace(start=45,title="A first",frames=frames,pace=np.zeros(100,int),
                           truth=np.array([2]),pure=np.array([True]),flags=np.zeros((4,1),bool),
                           chosen=np.zeros((4,1),int),assigned=np.full((4,1),2))
    page = M.live(data,38,"Opening")
    pixel = lambda x,y: page.image.getpixel((2*x,2*y))
    assert pixel(132,148)==(210,210,210)
    assert pixel(438,165)==ImageColor.getrgb(M.INK)
    assert pixel(548,165)!=ImageColor.getrgb(M.INK)
    assert pixel(929,454)==ImageColor.getrgb(M.COLORS[2])


def test_excerpts_include_first_motion_frame_by_frame_and_fit_under_55s():
    labels = np.repeat([2,0,2,1,0,2,1],[500,112,1888,500,2200,300,500])
    excerpts = list(M.excerpts(labels))
    assert excerpts[0][1][0]==38
    assert tuple(excerpts[2][1])==tuple(range(2471,2552))
    assert 3001 in excerpts[3][1] and 5201 in excerpts[4][1]
    ticks = np.concatenate([t for _,t in excerpts])
    assert np.all(np.diff(ticks)>0)
    assert 2*len(ticks)+17*M.FPS<55*M.FPS
