"""Task 00196. Test time alignment, causal rollout, controls and scoring without a trained model."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import drift_forecast as D
import wm_measures as W


class CountFrames:
    """Predict the next tick from the most recent one, with a distinct reconstruction."""
    def dream(self, obs, horizon, decode):
        assert obs.shape[1] == 24 and decode == "mode"
        torch.testing.assert_close(obs[:, 1:], obs[:, :-1] + 1)
        return obs[:, -1:] + torch.arange(1, horizon + 1, dtype=torch.uint8)[None, :, None, None]

    def codes(self, x):
        assert x.shape[1] == 4
        return x.float() / 255.

    def paint(self, z):
        return z + 2 / 255.


@pytest.mark.parametrize("gap", [0, 8, 16, 24])
def test_matched_endpoints_and_no_future_access(gap):
    model = CountFrames()
    frames = (100 * np.arange(2)[:, None] + np.arange(96)).astype(np.uint8)[..., None, None]
    e, s = np.array([1, 0]), np.array([60, 75])
    observed = frames.copy()
    for copy, tick in zip(e, s):
        observed[copy, tick-gap+1:] = 0
    pred, still = D.forecast(model, observed, e, s, gap, batch=1)
    np.testing.assert_array_equal(pred, frames[e[:, None], s[:, None] + np.arange(1-gap, 9)])
    np.testing.assert_array_equal(still, frames[e, s-gap] + 2)
    with pytest.raises(ValueError):
        D.forecast(model, frames, e, s*0+22+gap, gap)
    with pytest.raises(ValueError):
        D.forecast(model, frames, e, s*0+88, gap)


@torch.inference_mode()
@pytest.mark.parametrize("world, arm", [("discs", "Eight"), ("court", "Mask")])
def test_standard_rollout_against_manual_feedback_and_project_reader(world, arm, monkeypatch):
    torch.manual_seed(7)
    cfg = dict(tokens=16, block=8, clip=4, joint=1, wide=1, window=32, depth=4,
               d_model=16, layers=1, heads=2)
    m = D.L.Model(cfg) if arm == "Eight" else D.R.Model(dict(cfg, perturb="mask"))
    m.eval()
    torch.nn.init.normal_(m.predictor.out.weight, std=.1)
    monkeypatch.setattr(D.R, "draw", lambda *args, **kwargs: pytest.fail("No masking in evaluation"))
    exam = W.Exam(D.environment(world), seed=3001, copies=2, ticks=100, starts=(50, 76))
    e, s = exam.regular()
    things = exam.things(e, s+8)
    for gap in D.GAPS:
        pred, still = D.forecast(m, exam.frames, e, s, gap)
        z = m.codes(torch.from_numpy(exam.frames[e[:, None], s[:, None] - gap + np.arange(-23, 1)]))
        ref = []
        for _ in range(1 + gap // 8):
            assert z.shape[1] == 6
            future = z[:, -1:] + m.predictor.ahead_block(z)
            ref.append(future)
            z = torch.cat((z[:, 2:], future), 1)
        want = (m.paint(torch.cat(ref, 1)) * 255).round().clamp(0, 255).byte()
        np.testing.assert_array_equal(want, pred)
        row = D.evaluate(things, exam.frames[e, s+8], pred, still)
        for prefix, images in [("", pred[:, -1]), ("zero_", still)]:
            d, f, _ = W.read_things(exam, e, s+7, images[:, None])
            np.testing.assert_array_equal(row[prefix+"dist"], d[..., 0])
            np.testing.assert_array_equal(row[prefix+"found"], f[..., 0])
        if world == "discs":
            assert row["area"].shape == (2, len(e))


def test_hidden_ball_is_excluded():
    exam = W.Exam(D.environment("court"), seed=3001, copies=2, ticks=5, starts=(1,))
    e, s = exam.regular()
    exam.state["live"][0, 1] = False
    exam.state["ball"][1, 1] = [12, 63]
    dist, found = D.read(exam.things(e, s), exam.frames[e, s])
    assert np.isnan(dist[0]).all() and not found[0].any()
    assert (dist[1] == 0).all() and found[1].all()
