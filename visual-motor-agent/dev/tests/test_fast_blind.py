"""Task 00143: the fast weights (online.fast, task 00105) for a life that is given other frames than the real ones.

The fast step takes the gradient of the newest window alone. With one transformer it is given that window as the
update gave it (black frames, the model's own output), not the real frames: CudaModel.newest_fast(inputs=...). A black
life with the fast weights is given black frames in every pass, the fast step's too; a life that only dreams with the
fast weights learns its fast step on the frames it was given. With the four pieces and a blind spot it is refused."""
import os
import subprocess
import sys

import numpy as np
import pytest

DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, DEV)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent_lib  # noqa: E402
import cuda_lib  # noqa: E402
from test_fast import PC, UNI, batch, rule  # noqa: E402

pytestmark = pytest.mark.skipif(not cuda_lib.available(), reason="needs libvmcuda.so and a GPU")


class One:
    """A rollout of one window: what newest_fast asks of it."""

    def __init__(self, b):
        self.b = b

    def batch(self):
        return self.b


def test_the_fast_step_on_other_inputs_than_the_targets():
    agent = agent_lib.Agent(UNI, seed=5)
    m = cuda_lib.CudaModel(agent)
    m.set_batch(*batch(1))
    m.update(PC)                                                # the slow update: Adam's moments, step 1
    lam, k = 0.9, 10.0
    b = batch(21, S=1)
    black = (np.zeros_like(b[0]), b[1].copy())
    other = (batch(22, S=1)[0], b[1].copy())
    # the gradient of the window with its own frames as inputs, with black inputs, with other frames: three gradients
    grads = []
    for inputs in (None, black, other):
        m.set_batch(*b)
        if inputs is not None:
            m.set_uni_inputs(*inputs)
        m.loss_and_grads(PC)
        grads.append(m.grads().copy())
    assert np.abs(grads[0] - grads[1]).max() > 1e-6 and np.abs(grads[1] - grads[2]).max() > 1e-6
    # newest_fast with inputs takes the rule's step on the gradient with those inputs; S stays as it was
    F = np.zeros(agent.num_params)
    for inputs, G in ((black, grads[1]),):
        v, P0 = m.fast(1), m.params().astype(np.float64)
        m.newest_fast(One(b), lam, k, PC, inputs=inputs)
        want = rule(F, G, v, 1, lam, k)
        np.testing.assert_allclose(m.fast(0), want, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(m.params() - m.fast(0), P0 - F, rtol=0, atol=2e-6)
        assert np.abs(m.fast(0) - rule(F, grads[0], v, 1, lam, k)).max() > 1e-4       # and not the step on the real frames
    m.close()
    agent.close()


def test_without_inputs_the_fast_step_is_as_it_was():
    agent = agent_lib.Agent(UNI, seed=6)
    m = cuda_lib.CudaModel(agent)
    m.set_batch(*batch(1))
    m.update(PC)
    b = batch(31, S=1)
    m.set_batch(*b)
    m.loss_and_grads(PC)
    G, v = m.grads().copy(), m.fast(1)
    m.newest_fast(One(b), 0.99, 1.0, PC)
    np.testing.assert_allclose(m.fast(0), rule(np.zeros(agent.num_params), G, v, 1, 0.99, 1.0), rtol=1e-5, atol=1e-7)
    m.close()
    agent.close()


def watched_life(tmp_path, monkeypatch, sets):
    """A court life of 40 ticks in this process: every update's and every fast step's targets and inputs."""
    import lifetime
    ups, fasts = [], []
    update, newest = cuda_lib.CudaModel.update_rollout, cuda_lib.CudaModel.newest_fast

    def watched(self, ro, ppo_cfg, agent, **kw):
        ups.append((ro.img.swapaxes(0, 1)[..., 0].copy(), None if kw.get("inputs") is None else np.array(kw["inputs"][0])[..., 0].copy()))
        return update(self, ro, ppo_cfg, agent, **kw)

    def watched_fast(self, ro, lam, k, ppo_cfg, inputs=None):
        fasts.append((ro.img.swapaxes(0, 1)[..., 0].copy(), None if inputs is None else np.array(inputs[0])[..., 0].copy(), lam, k))
        return newest(self, ro, lam, k, ppo_cfg, inputs=inputs)

    monkeypatch.setattr(cuda_lib.CudaModel, "update_rollout", watched)
    monkeypatch.setattr(cuda_lib.CudaModel, "newest_fast", watched_fast)
    out = str(tmp_path / "run")
    monkeypatch.setattr(sys, "argv", ["lifetime.py", "--config", os.path.join(DEV, "configs", "W1_breakout.json"), "--seed", "1", "-o", out]
                        + sum([["--set", s] for s in ["online.steps=40", "online.log_every=20", "online.save_every=40", "online.store_warmup=0",
                                                      "online.fast=0.9", "online.fast_k=10"] + sets], []))
    lifetime.main()
    return out, ups, fasts


@pytest.mark.parametrize("batch_size", [8, 1])
def test_a_black_life_with_the_fast_weights_is_given_black_in_every_pass(tmp_path, monkeypatch, batch_size):
    import pred_show as P
    out, ups, fasts = watched_life(tmp_path, monkeypatch, ["online.blind=[0,0,64,64]", "online.batch=%d" % batch_size, "online.pred_score=1",
                                                           "online.pred_record=40"])
    assert len(ups) == len(fasts) == 40 - 8 + 1
    for (target, inp), (ftarget, finp, lam, k) in zip(ups, fasts):
        assert inp is not None and not inp.any() and target.shape == inp.shape == (batch_size, 8, 64, 64)   # the update: black
        assert finp is not None and not finp.any() and finp.shape == (1, 8, 64, 64)                          # the fast step: black too
        assert (ftarget == target[:1]).all() and target.any() and (lam, k) == (0.9, 10.0)                    # its targets: the newest window's real frames
    rows = P.metrics(out)
    assert all(r["fast_ratio"] > 0 for r in rows) and os.path.exists(os.path.join(out, "ckpt_final_fast.npy"))
    z = np.load(os.path.join(out, "pred_frames.npz"))
    assert z["tick"].tolist() == list(range(1, 41)) and (z["pred"][10] != z["pred"][39]).any()                # it learns: the picture changes


def test_a_dreaming_life_with_the_fast_weights(tmp_path, monkeypatch):
    out, ups, fasts = watched_life(tmp_path, monkeypatch, ["online.mix=1", "online.mix_live=1", "online.batch=1", "online.mix_record=40"])
    m = np.load(os.path.join(out, "mix_frames.npz"))
    given = {int(t): f for t, f in zip(m["tick"], m["seen"])}
    assert len(ups) == len(fasts) == 33 and (m["mask"] == 1).all()
    for k, ((target, inp), (ftarget, finp, _, _)) in enumerate(zip(ups, fasts)):
        assert all((finp[0, s] == given[k + 1 + s]).all() for s in range(8))        # the fast step: the frames the model was given
        assert (finp == inp[:1]).all() and (ftarget == target[:1]).all()            # the update's newest window, inputs and targets
        assert (finp != ftarget).any()                                               # and not the real frames


def test_the_four_pieces_with_a_blind_spot_refuse_the_fast_weights(tmp_path):
    cmd = [sys.executable, os.path.join(DEV, "lifetime.py"), "--config", os.path.join(DEV, "configs", "W_discs.json"), "--seed", "1",
           "-o", str(tmp_path / "run"), "--set", "online.steps=16", "--set", "online.fast=0.9", "--set", "online.blind=[0,0,8,8]"]
    r = subprocess.run(cmd, cwd=DEV, capture_output=True, text=True)
    assert r.returncode != 0 and "needs one transformer" in r.stderr
