
import numpy as np

import sooner_media as M


def test_forecast_comparison_preserves_counts_and_uses_eligible_paddles():
    pct = dict(A=99,joint=74,D=80,E=81,Discs=55,poison=64)
    row = dict(pct=pct,paddle=dict(hits=727,n=1024),ball=dict(hits=1,n=1005))
    assert M.summary(row)==(74,80,81,55,64,727*100/1024,1)


def test_gate_retains_the_geometric_threshold_and_only_relaxes_motion(tmp_path):
    frames = np.arange(95,dtype=np.uint8)[:,None,None]
    frames[80:] += 8
    x = {k:np.full(64,-1.) for k in ("agreement","required","cosine","near","far")}
    x.update(armed=np.zeros(64,bool),cede=np.zeros(64,bool),requests=np.arange(64)>=32)
    for k,v in dict(agreement=.8,required=.98,cosine=.3,near=9.,far=8+8*8/24).items():
        x[k][-1] = v
    path = tmp_path/"data.npz"
    np.savez(path,**x)
    assert not M.trial(path,frames,2).rows[64].passed
    x["armed"][-1] = True
    np.savez(path,**x)
    assert M.trial(path,frames,1).rows[64].passed
    x["cosine"][-1] = .45
    x["armed"][-1] = False
    np.savez(path,**x)
    assert not M.trial(path,frames,1).rows[64].passed
