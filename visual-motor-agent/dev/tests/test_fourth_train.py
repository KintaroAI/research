"""Continuity and observation boundaries for the Breakout continuation."""
import numpy as np
import pytest

import absence_train
import fourth_inputs as I
import fourth_route as R


def test_no_clock_or_learner_reset_on_arrival():
    # The very first mixed window can still go to the previous, stable writer.
    prior = np.full(31,2,np.uint8)
    new = np.ones(60,np.uint8)
    new[0] = 2
    ok = absence_train.mask("Steady",new,prior)
    np.testing.assert_array_equal(np.flatnonzero(ok),np.r_[0,32:60])


def test_court_starts_with_observe_and_advances_once_per_tick():
    frames,success = I.court(60)
    assert frames.dtype == np.uint8 and frames.shape == (60,64,64)
    assert success.dtype == bool and not success[0]
    cfg = I.tapes.make_config(I.tapes.environments()["court"],auto_reset=True)
    reference = I.tapes.make_world(1,cfg,seed=334)
    np.testing.assert_array_equal(frames[0],reference.observe()["image"][0,...,0])
    for j in range(1,len(frames)):
        observed,_,_,info = reference.step(np.zeros((1,3)))
        np.testing.assert_array_equal(frames[j],observed["image"][0,...,0])
        assert success[j] == info["success"][0]


def test_input_has_only_pixels_and_correct_parent_seam(tmp_path,monkeypatch):
    previous = np.lib.format.open_memmap(tmp_path/"frames.npy",mode="w+",dtype="u1",shape=(240031,64,64))
    previous[-31:] = np.arange(31)[:,None,None]
    with pytest.raises(ValueError,match="Wrong input"):
        I.continuation(tmp_path)
    monkeypatch.setattr(I,"verify",lambda path,sha:path)
    monkeypatch.setattr(I,"LENGTH",60)
    frames,record = I.continuation(tmp_path)
    assert set(record)=={"success"} and frames.shape==(91,64,64)
    np.testing.assert_array_equal(frames[:31],previous[-31:])
    np.testing.assert_array_equal(frames[31:],I.court(60)[0])


def test_production_checkpoints_even_in_the_last_half():
    assert I.SAVES[:5]==(0,500,3000,6000,12000)
    assert I.SAVES[5:]==tuple(range(24000,48001,4000))
    assert I.CHECKPOINTS==tuple(sorted((*I.SAVES,1000)))
    assert I.LENGTH==48000
    assert R.visible.__module__=="fourth_eval"
