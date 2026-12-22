from types import SimpleNamespace

import numpy as np

from sevenback_inputs import schedule
import sevenback_media as M


def test_two_court_to_g_returns_are_selected_by_schedule():
    visits = M.timeline(*schedule())
    assert len(visits)==84 and visits[-1].end==48000
    first,second = [v for v in visits if v.world=="G"][:2]
    assert [first.length,second.length]==[96,384]
    for v in first,second:
        assert visits[v.index-1].world=="Breakout"
        assert visits[v.index-1].end==v.start


def test_provisional_tail_is_counted_without_merging_separate_runs():
    writes = np.r_[np.full(40,4),0,5,np.full(49,4),5,np.full(64,4)]
    assert M.g_progress(writes,40,42)==(0,None,False)
    assert M.g_progress(writes,40,91)==(49,None,False)
    assert M.g_progress(writes,40,len(writes))==(49,None,True)
    assert M.g_progress(writes,92,len(writes))==(64,156,False)


def test_midpoints_exclude_384_tick_departures():
    visits = M.timeline([2,2],[384,512])
    r = SimpleNamespace(rows={(t,""):{"pct":{"DG":p}} for t,p in [(384,70),(768,80),(896,60)]})
    assert M.means(r,visits,"DG","",True)==(80,1)
    assert M.means(r,visits,"DG","",False)==(65,2)


def test_late_minimum_keeps_both_readouts_separate():
    r = SimpleNamespace(rows={})
    for t in M.TICKS:
        for m in M.MODES:
            low = 48000 if m else 24000
            hits = 0 if t<24000 else (7 if m else 6) if t==low else 9
            r.rows[t,m] = {"paddle":{"hits":hits,"n":10}}
    assert M.retention(r,"paddle")== (60,70)


def test_fixed_reference_and_private_forecasts_use_distinct_hashes(tmp_path):
    ref = np.arange(8,dtype=np.float32)
    ids = np.array([0,2,4])
    values = np.ones((5,3),np.float32)
    v = SimpleNamespace(end=512,world="G")
    c = SimpleNamespace(index=1,horizon=7)
    np.savez(tmp_path/"512.npz",indices=ids,values=values)
    folder = tmp_path/"forecasts"
    folder.mkdir()
    for slot,row in ((4,values[4]),(5,ref[ids])):
        sample = np.zeros((2,8,64,64),np.uint8)
        sample[1,6] = slot+1
        np.savez(folder/f"G_{M.fingerprint(row)}.npz",sample=sample)
    for slot in 4,5:
        selected,img = M.prediction(tmp_path,tmp_path,v,c,slot,ref)
        assert selected==slot and np.all(img==slot+1)


def test_only_moments_grow_as_histories_return():
    assert M.persistent(1)==573696
    assert M.persistent(5)==1079552
    assert M.persistent(5)-M.persistent(1)==4*2*15808*4
