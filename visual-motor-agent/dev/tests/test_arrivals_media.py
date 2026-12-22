import numpy as np
import pytest

import arrivals_media as M


def test_paired_goal_requires_timely_pure_release_and_complete_refusal():
    pairs = [(62,None),(63,2500),(100,None),(500,None),(501,None),(None,None),(4096,4096)]
    assert M.totals(pairs)==(2,3,1,2,2)
    assert not M.timely(None,4096)


def test_recording_windows_exclude_padding_and_reset_prefix():
    movie = np.arange(2*M.STRIDE+31)
    x = M.section(movie,1)
    assert x[0]==M.STRIDE and x[-1]==M.STRIDE+30+M.WIDTH
    with pytest.raises(ValueError):
        M.section(movie,2)


def test_only_temporal_factor_relaxes(tmp_path):
    frames = np.arange(2*32+31,dtype=np.int16)[:,None,None]
    frames = frames.astype(np.uint8)
    # A late peak of nine surrounded by one-tick changes can qualify only under Relaxed.
    frames[80:] += 8
    values = {k:np.full(64,-1.) for k in ("agreement","required","cosine","near","far")}
    values.update(armed=np.zeros(64,bool),cede=np.zeros(64,bool),requests=np.arange(64)>=32)
    near,far = M.distances(frames,64)
    assert near.max()<far.mean()<=2*near.max()
    for k,v in dict(agreement=.8,required=.98,cosine=.3,near=near.max(),far=far.mean()).items():
        values[k][-1] = v
    path = tmp_path/"log.npz"
    np.savez(path,**values)
    assert not M.trial(path,frames,2).rows[64].passed
    values["armed"][-1] = True
    np.savez(path,**values)
    assert M.trial(path,frames,1).rows[64].passed
