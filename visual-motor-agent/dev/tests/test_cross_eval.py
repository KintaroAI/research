"""Check which frames enter each branch of the motion and page exams."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import cross_discs
import cross_eval as E


def test_histories_are_the_only_forecast_inputs(tmp_path, monkeypatch):
    folder = tmp_path/"Run"
    folder.mkdir()
    (folder/"info.json").write_text(json.dumps(dict(tests=["A", "D", "Discs"], saves=[0, 96000])))
    tests = {name: E.C.exam(name) for name in ("A", "D")}
    tests["Discs"] = dict(history=object(), future=object())
    monkeypatch.setattr(E.C, "exam", tests.__getitem__)
    monkeypatch.setattr(cross_discs, "cases", lambda: (tests["Discs"]["history"], tests["Discs"]["future"]))
    codec, net = object(), SimpleNamespace(parameters=lambda: ())
    monkeypatch.setattr(E, "initial", lambda *a: (codec, net))
    monkeypatch.setattr(E, "checkpoint", lambda folder, t, mode: {"weights": SimpleNamespace(cuda=lambda: t)})
    monkeypatch.setattr(E.M, "bind", lambda t, params: setattr(net, "t", t))
    monkeypatch.setattr(E, "motion", lambda c, p, x: (c, p, x))
    monkeypatch.setattr(E, "forecasts", lambda c, p, mode, x: (c, p, x))
    seen = []

    def collect(path, result, verify):
        model, predictor, frames = result
        name = path.name.split("_")[0]
        assert model is codec and verify
        if predictor is None:
            assert frames is tests[name]["future"]
            assert path == folder/f"{name}_optical.npz"
        else:
            assert predictor is net and frames is tests[name]["history"]
            assert path == folder/f"{name}_forecast_{net.t}.npz"
        seen.append(path)

    monkeypatch.setattr(E, "store", collect)
    E.evaluate(tmp_path, tmp_path, True, "Run")
    assert len(set(seen)) == len(seen) == 9


def test_motion_uses_final_context_and_joint_residuals():
    class Codec:
        @staticmethod
        def codes(frames):
            return frames[:, :, :1, :1].float()

        @staticmethod
        def paint(z):
            return z.expand(-1, -1, 64, 64)/255

    class Predictor:
        @staticmethod
        def ahead_block(z):
            assert z.shape == (64, 24, 1, 1)
            return torch.arange(1, 9)[None, :, None, None]

    history = np.broadcast_to(np.arange(24, dtype=np.uint8)[None, :, None, None], (1024, 24, 64, 64)).copy()
    outputs = E.motion(Codec(), Predictor(), history, "cpu")["pixels"]
    assert outputs.shape == (1024, 8, 64, 64) and outputs.dtype == np.uint8
    assert np.all(outputs == np.arange(24, 32)[None, :, None, None])
    np.testing.assert_array_equal(E.motion(Codec(), None, outputs, "cpu")["pixels"], outputs)
    with pytest.raises(ValueError):
        E.motion(Codec(), Predictor(), outputs, "cpu")
    with pytest.raises(ValueError):
        E.motion(Codec(), None, history, "cpu")
