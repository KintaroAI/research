"""Task 00310. Check rate provenance, comparison periods and the disputed episode."""
import json
from types import SimpleNamespace

import pytest

import packed_media as M


@pytest.mark.parametrize("rate,lr",[("Triple",.00009),("Ten",.0003)])
def test_both_arms_must_use_the_preferred_rate(tmp_path,rate,lr):
    decision = {"advance":True,"preferred":rate,"arms":{rate:{"lr":lr}}}
    (tmp_path/"summary.json").write_text(json.dumps(decision))
    for arm in M.ARMS:
        (tmp_path/arm).mkdir()
        (tmp_path/arm/"info.json").write_text(json.dumps({"rate":rate,"lr":lr}))
    assert M.rate_info(tmp_path,tmp_path)==(rate,lr)
    (tmp_path/"Spread"/"info.json").write_text(json.dumps({"rate":rate,"lr":.00003}))
    with pytest.raises(ValueError,match="rate changed"):
        M.rate_info(tmp_path,tmp_path)


def test_post_24k_dip_counts_even_if_the_final_score_recovers():
    data = SimpleNamespace(scores={})
    for t in M.SAVES:
        key = {"joint":60 if t else 0,"D":80,"Discs":45}
        data.scores["Guard",t] = {"Key":key}
    data.scores["Guard",M.AFTER]["Key"]["D"] = 41
    result = M.progress(data,"Guard")
    assert result.first==500 and result.hits==len(M.REQUIRED)-1
    assert result.low==[60,41,45]
    assert result.joint==[60]*4 and result.mean==60


def test_forced_d_is_independent_of_the_visual_lookup():
    row = {"First":{"D":11},"Key":{"D":42},"Auto":{"D":91}}
    data = SimpleNamespace(items={"Packed":SimpleNamespace(scores={("Spread",M.BEFORE):row})})
    assert M.forced(data,"Packed","Spread",M.BEFORE)==11


def test_each_reading_is_visible_and_the_dispute_is_held(monkeypatch):
    for f in ("acquisition","retention","endpoints"):
        monkeypatch.setattr(M,f,lambda data:None)
    monkeypatch.setattr(M,"snapshot",lambda data,t:t)
    frames = list(M.scenes(None))
    assert sum(n for t,n in frames)<55*M.FPS
    assert [t for t,n in frames if t is not None]==list(M.SAVES)
    assert min(dict(frames)[t] for t in (349500,350000))>=2*M.FPS
