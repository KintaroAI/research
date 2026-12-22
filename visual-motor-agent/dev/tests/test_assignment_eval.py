"""Tasks 00295–296. The automatic decision and the informed diagnostic stay separate."""
import numpy as np
import pytest

import assignment_eval as E
import suffix_scores


def test_automatic_uses_both_costs_and_breaks_ties_like_suffix():
    loss = np.array([[[1,1],[1,2],[3,2]],[[2,0],[2,0],[1,5]]],np.float32)
    np.testing.assert_array_equal(E.choose(loss),[0,1,0])
    np.testing.assert_array_equal(E.choose(loss),suffix_scores.decide(loss),strict=True)
    np.testing.assert_array_equal(E.choose(loss[:1]),[0,0,0])
    for bad in (-1,np.nan,np.inf):
        loss[0,0,0] = bad
        with pytest.raises(ValueError):
            E.choose(loss)


def test_third_competes_on_every_history_with_low_index_tie_breaking():
    assert [E.copies(arm) for arm in E.CAPACITY]==[2,3,3]
    loss = np.array([[[1,1],[2,2],[1,1]],[[1,1],[2,1],[2,2]],[[1,1],[1,2],[1,0]]],np.float32)
    np.testing.assert_array_equal(E.choose(loss),[0,1,2])
    with pytest.raises(ValueError):
        E.choose(np.concatenate((loss,loss[:1])))


def test_snapshot_checks_clocks_and_copy_count(tmp_path):
    path = tmp_path/"500.npz"
    weights = np.arange(6,dtype=np.float32).reshape(2,3)
    for counts in ((0,469),(0,468),(1,468)):
        np.savez(path,weights=weights,steps=E.PRIOR+np.array(counts,np.int64))
        if counts==(0,469):
            np.testing.assert_array_equal(E.snapshot(tmp_path,500,2,3),weights,strict=True)
            with pytest.raises(ValueError,match="model"):
                E.snapshot(tmp_path,500,1,3)
        else:
            with pytest.raises(ValueError,match="clocks"):
                E.snapshot(tmp_path,500,2,3)


def test_saved_decisions_and_future_indices_are_checked(tmp_path,monkeypatch):
    path = tmp_path/"test_0.npz"
    monkeypatch.setattr(E,"ROWS",{w:3 for w in E.WORLDS})
    monkeypatch.setattr(E,"SAMPLES",{w:(2,0) for w in E.WORLDS})
    arrays = {}
    for w in E.WORLDS:
        arrays[w+"_loss"] = np.zeros((2,3,2),np.float32)
        arrays[w+"_choice"] = np.zeros(3,np.uint8)
        images = np.broadcast_to(np.arange(48,dtype=np.uint8).reshape(2,3,8,1,1),(2,3,8,64,64))
        arrays[w+"_pixels"] = images[:, :, 7 if w=="Discs" else 6]
        arrays[w+"_sample"] = images[:, [2,0]]
    np.savez(path,**arrays)
    E.read(path,2)
    arrays["A_choice"][0] = 1
    np.savez(path,**arrays)
    with pytest.raises(AssertionError):
        E.read(path,2)
    arrays["A_choice"][0] = 0
    arrays["Discs_sample"][1,1,7] = 0
    np.savez(path,**arrays)
    with pytest.raises(AssertionError):
        E.read(path,2)


@pytest.mark.parametrize("n",[1,2,3])
def test_informed_selects_per_world_by_forced_scores_and_food_only(monkeypatch,n):
    def mock_score(file,targets):
        with np.load(file) as f:
            a,d,discs = (f[w].reshape(-1,64,64)[:,0,0]/max(1,n-1) for w in E.WORLDS)
        return dict(pct=dict(A=100*(1-a.mean()),D=100*d.mean(),Discs=100*discs.mean()),
                    Discs=dict(poison=dict(hits=int(2048*(1-discs.mean())),n=2048)))

    monkeypatch.setattr(E.joint_scores,"score",mock_score)
    choices = {w:(np.arange(size)%n).astype(np.uint8) for w,size in E.ROWS.items()}
    pixels = {w:np.broadcast_to(np.arange(n,dtype=np.uint8)[:,None,None,None],(n,size,64,64))
              for w,size in E.ROWS.items()}
    rows = E.scores(choices,pixels,None)
    if n==1:
        assert "Second" not in rows
        assert rows["Auto"]==rows["First"]==rows["Informed"]
    elif n==2:
        assert rows["Auto"]["pct"]==dict(A=50,D=50,Discs=50,poison=50)
        assert rows["Auto"]["choice"]["A"]==[448,448]
        assert rows["Informed"]["pct"]==dict(A=100,D=100,Discs=100,poison=0)
        assert rows["Informed"]["choice"]==dict(A=[896,0],D=[0,896],Discs=[0,1024])
    else:
        assert rows["Auto"]["choice"]["A"]==[299,299,298]
        assert rows["Third"]["pct"]==dict(A=0,D=100,Discs=100,poison=0)
        assert rows["Informed"]["pct"]==dict(A=100,D=100,Discs=100,poison=0)
        assert rows["Informed"]["choice"]==dict(A=[896,0,0],D=[0,0,896],Discs=[0,0,1024])
