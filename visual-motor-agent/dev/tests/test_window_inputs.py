import numpy as np
import torch
import window_inputs as W


def test_clip_bounds(monkeypatch):
    class Model:
        def codes(self,x):
            return x[:,::4,None,None,None].float()
    def predict(codec,net,z):
        return z,None
    def costs(z,_,y,x):
        return torch.stack((z[:,0,0,0,0],x[:,0]),1)
    monkeypatch.setattr(W,"predict",predict)
    monkeypatch.setattr(W,"costs",costs)
    monkeypatch.setattr(W.S,"feature",lambda x:x)
    scores,z = W.probe(Model(),None,torch.arange(32)[None])
    np.testing.assert_array_equal(scores[0],[[0,16],[8,24],[0,24]])
    assert z.max()==20
