import numpy as np
import pytest

from visual_choice import choose


def test_uint8_loss_and_tie_to_original():
    clip = np.full((3,4,64,64),255,np.uint8)
    a,b = clip.copy(),clip.copy()
    a[0] = 0
    b[1] = 0
    a[2,1,1,1] = b[2,2,5,6] = 0
    r = choose(clip,a,b)
    assert r["choice"].tolist() == [True,False,False]
    assert r["original"].tolist() == [255*4*64*64,0,255]
    assert r["standard"].tolist() == [0,255*4*64*64,255]


def test_all_frames_and_rows_independent():
    x = np.zeros((4,4,64,64),np.uint8)
    a,b = x.copy(),x.copy()
    a[:,0,0,0] = [5,4,3,2]
    b[:,3,0,0] = [3,3,3,3]
    hits = choose(x,a,b)["choice"]
    assert hits.tolist() == [True,True,False,False]
    order = [0,1,2,3,2,0,1]
    np.testing.assert_array_equal(choose(x[order],a[order],b[order])["choice"],hits[order])


def test_no_extra_frames():
    x = np.zeros((3,5,64,64),np.uint8)
    with pytest.raises(ValueError):
        choose(x,x,x)


def test_permutation_and_shift_are_in_mixed_order():
    import visual_choice_score as score
    order = np.random.default_rng(4).permutation(3144)
    bits = np.arange(3144)%3 == 0
    paths = score.routes(order,bits)
    assert tuple(paths)==score.ARMS
    np.testing.assert_array_equal(paths["Chosen"][order],bits)
    np.testing.assert_array_equal(paths["Shuffled"][order],np.r_[bits[-1],bits[:-1]])
    assert paths["Shuffled"].sum()==bits.sum()
    assert paths["Labeled"].sum()==1224 and paths["Labeled"][1920:].all()
    with pytest.raises(AssertionError):
        score.routes(np.zeros_like(order),bits)


def test_selection_is_per_clip_and_pure():
    from visual_choice_score import select
    x = np.arange(6).reshape(3,2)
    y = x+1
    np.testing.assert_array_equal(select(np.array([True,False,True]),x,y),[[1,2],[2,3],[5,6]])
    np.testing.assert_array_equal(x,np.arange(6).reshape(3,2))
