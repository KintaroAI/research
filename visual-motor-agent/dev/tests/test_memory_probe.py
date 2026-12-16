"""CPU stand-ins for the missing-observation and paired-state probes."""
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import memory_probe as P
import wm_measures as W


class Recall:
    """Remember the last image exactly. Under Recent forget it after six clips."""

    def __init__(self, recent=False):
        self.recent = recent

    def context(self, x):
        assert x.size(1) == 64
        return x[:, -1], x[:, -24::4], torch.zeros(len(x), 6, dtype=torch.bool)

    def advance_gap(self, ctx, gap):
        memory, recent, flags = ctx
        if self.recent and gap >= 24:
            memory = torch.zeros_like(memory)
        missing = flags.clone()
        missing[:, -gap // 4:] = True
        return memory, recent.masked_fill(missing[..., None, None], 0), missing

    def roll(self, ctx, n):
        return ctx[0][:, None].expand(-1, n, -1, -1)


def test_swap_and_reset_across_prediction_batches():
    e, s = np.repeat(np.arange(16), 8), np.tile(np.arange(8), 16)
    frames = torch.arange(len(e), dtype=torch.uint8)[:, None, None, None].expand(-1, 64, 2, 2)
    partner = P.partners(e, s)
    np.testing.assert_array_equal(s[partner], s)
    np.testing.assert_array_equal(e[partner], (e + 8) % 16)
    for arm in ("Carry", "Recent"):
        outputs, checks = P.predict(Recall(arm == "Recent"), frames, partner, arm, True)
        assert checks["swap_equal"].all() and checks["reset_equal"].all()
        assert checks["pair_different"].all() == (arm == "Carry")
        np.testing.assert_array_equal(checks["swap_clip_hash"], checks["clip_hash"][partner])
        np.testing.assert_array_equal(checks["reset_clip_hash"], checks["reset_clip_hash"][partner])
        for gap in (32, 64):
            np.testing.assert_array_equal(outputs["swap_"][gap], outputs[""][gap][partner])
            assert not outputs["reset_"][gap].any()


def test_full_clips_are_checked_even_when_last_images_agree():
    x = torch.zeros(16, 64, 2, 2, dtype=torch.uint8)
    other = (np.arange(16) + 8) % 16

    class Leaky(Recall):
        def roll(self, ctx, n):
            out = super().roll(ctx, n).clone()
            out[:, 0, 0, 0] = torch.arange(len(out))
            return out

    with pytest.raises(ValueError, match="intervention failed"):
        P.predict(Leaky(), x, other, "Carry", True)


def test_targets_at_gap_plus_eight_and_pair_credit():
    cfg = Path(__file__).resolve().parents[1] / "configs/W1_discs.json"
    env = json.loads(cfg.read_text())["env"]
    exam = W.Exam(env, seed=W.WORK_SEED, copies=16, ticks=136, starts=(63,))
    data = P.score(Recall(), "Carry", exam, 120000)
    e, s, partner = (data[k] for k in ("e", "s", "partner"))
    frame = exam.frames[e, s]
    for i, gap in enumerate(P.GAPS):
        d, found, _ = W.read_things(exam, e, s + gap + 7, frame[:, None])
        np.testing.assert_array_equal(data["dist"][..., i], d[..., 0])
        np.testing.assert_array_equal(data["found"][..., i], found[..., 0])
        target = exam.frames[e, s + gap + 8]
        np.testing.assert_equal(data["sq"][:, i], W.sq(frame, target))
        np.testing.assert_equal(data["other_sq"][:, i], W.sq(frame, target[partner]))
    np.testing.assert_equal(data["swap_sq"], data["other_sq"][partner, -2:])
    np.testing.assert_equal(data["reset_sq"], data["reset_other_sq"][partner])
    np.testing.assert_equal(P.measure(data, "reset_")["own"], [.5, .5])
    data["other_sq"] = data["sq"]
    np.testing.assert_equal(P.measure(data)["own"], np.full(5, .5))
    np.testing.assert_equal(P.measure(data)["tie"], np.ones(5))


def test_single_autoregresses_through_the_gap():
    class Single:
        def dream(self, x, length):
            assert x.size(1) == 64 and length == 72
            return torch.arange(1, length + 1)[None, :, None, None].expand(len(x), -1, 2, 2)

    out, checks = P.predict(Single(), torch.empty(3, 64, 2, 2), None, "Single", True)
    assert not checks and list(out) == [""]
    assert [image[0, 0, 0] for image in out[""].values()] == [8, 16, 24, 40, 72]


def test_decision_per_gap_and_reader():
    data = {f"{arm}_{field}": np.zeros((4, 2, 6, 5)) for arm in P.ARMS for field in ("food", "centre")}
    data["Carry_food"][:3, :, 0, 3] = 93 / 512
    result = P.decisions(data)
    assert len(result) == 20
    for arm in ("Recent", "Single"):
        key = f"Carry minus {arm}"
        assert result[key + " food gap 32"]["verdict"] == "ahead"
        assert result[key + " food gap 32"]["omissions"] == ["unresolved"] + ["ahead"] * 5
        assert result[key + " centre gap 32"]["verdict"] == "unresolved"
        assert result[key + " food gap 0"]["verdict"] == "unresolved"


def test_summary_keeps_interventions_at_the_endpoint_only(tmp_path, capsys):
    e, s = np.repeat(np.arange(16), 16), np.tile(np.arange(16), 16)
    marks = {name: str(seed) for name, seed in P.EXAMS.items()}
    a = dict(e=e, s=s, partner=P.partners(e, s), gaps=P.GAPS, kinds=["food", "food", "poison", "poison"])
    for key in ("found", "cfound"):
        a[key] = np.ones((4, 256, 5), bool)
    for key in ("dist", "cdist"):
        a[key] = np.zeros((4, 256, 5))
    for key in ("sq", "other_sq"):
        a[key] = np.full((256, 5), 4096)
    last = dict(a, swap_equal=np.ones((256, 2), bool), reset_equal=np.ones((256, 2), bool),
                pair_different=np.zeros((256, 2), bool))
    for prefix in ("", "swap_", "reset_"):
        last[prefix + "clip_hash"] = np.zeros((256, 2, 32), np.uint8)
        if prefix:
            for field in ("dist", "found", "cdist", "cfound", "sq", "other_sq"):
                last[prefix + field] = a[field][..., -2:]
    for arm in P.ARMS:
        for seed in (1, 2):
            for step in P.STEPS:
                for path, meta in P.records(tmp_path, marks, arm, seed, step):
                    P.save(path, last if arm != "Single" and step == 120000 else a, meta)
    summary = P.collect(tmp_path, marks)
    assert summary["Carry_food"].shape == (4, 2, 6, 5)
    assert summary["Recent_swap_own"].shape == (4, 2, 2)
    assert (summary["Carry_reset_own"] == .5).all()
    assert (summary["Single_rmse"] == 1).all()
    assert "Single_swap_own" not in summary
    P.report(summary, P.decisions(summary))
    assert "Carry minus Recent food gap 32" in capsys.readouterr().out
