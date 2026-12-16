"""Paired gap figures against CPU stand-ins and the real probe implementation."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

import memory_media as A


class StandIn:
    def __init__(self, arm, seed):
        self.cfg = {"memory": arm.lower()}
        self.seed = seed

    def context(self, x):
        assert x.shape[1] == 64
        return x[:, -1], x[:, -24::4], torch.zeros(len(x), 6, dtype=torch.bool)

    def advance_gap(self, ctx, gap):
        state, recent, flags = ctx
        if self.cfg["memory"] == "recent":
            state = torch.zeros_like(state)
        return state + gap, torch.zeros_like(recent), torch.ones_like(flags)

    def roll(self, ctx, n):
        return ctx[0][:, None] + self.seed + torch.arange(1, n + 1, dtype=torch.uint8)[None, :, None, None]

    def dream(self, x, n):
        return self.roll(self.context(x), n)


def test_matching_pair_and_probe_records(tmp_path, monkeypatch):
    e, s = np.arange(16), np.full(16, 1075)
    frames = np.broadcast_to((e[:, None] * 10 + np.arange(1148)).astype(np.uint8)[:, :, None, None],
                             (16, 1148, 8, 8)).copy()
    exam = SimpleNamespace(frames=frames, regular=lambda: (e, s), S=8, seed=3001)
    monkeypatch.setattr(A, "examples", lambda exam: ([0, 0], [200, 1075]))
    monkeypatch.setattr(A.P, "exam_for", lambda env, name: exam if name == "spare3001" else None)
    obs = torch.from_numpy(frames[:, 1012:1076])
    other = (e + 8) % 16
    idx, pair = A.pair(exam)
    np.testing.assert_array_equal(idx, [0, 8])
    torch.testing.assert_close(pair, obs[idx].repeat(A.P.BATCH // 2, 1, 1, 1))
    single = tmp_path / "baseline"

    def load(path, device):
        arm, seed = path.parent.name.split("_s")
        assert device == "cpu" and path.name == "ckpt_00120000.pt"
        assert path.parent.parent == (single if arm == "Single" else tmp_path)
        return StandIn(arm, int(seed))

    monkeypatch.setattr(A.M, "load", load)
    monkeypatch.setattr(A.L, "load", load)
    (tmp_path / "Carry_s1").mkdir()
    (tmp_path / "Carry_s1/info.json").write_text(json.dumps({"config": {"env": {}}}))
    for arm in A.P.ARMS:
        for seed in (1, 2):
            readings, checks = A.P.predict(StandIn(arm, seed), obs, other, arm, True)
            rec = dict(e=e, s=s, partner=other, gaps=A.P.GAPS, **checks)
            if arm == "Single":
                for key, copies in (("sq", e), ("other_sq", other)):
                    rec[key] = np.stack([A.P.W.sq(readings[""][g], frames[copies, s + g + 8])
                                         for g in A.P.GAPS], axis=1)
            life = f"{arm}_s{seed}"
            meta = dict(life=life, step=120000, exam="spare3001", seed=3001, frames=A.P.fingerprint(exam),
                        training_seed=seed, starts=16, gaps=list(A.P.GAPS), batch=A.P.BATCH)
            A.P.save(tmp_path / "probe/spare3001" / f"{life}_120000", rec, meta)

    rims = []
    monkeypatch.setattr(A.V, "outlines", lambda d, ex, copy, tick, *args: rims.append((copy, tick)))
    A.render(tmp_path, single, tmp_path, [32, 64])
    assert rims == [(0, 1115), (8, 1115)] * 2 + [(0, 1147), (8, 1147)] * 2
    for gap in [32, 64]:
        path = tmp_path / f"gap{gap}.png"
        with Image.open(path) as im:
            assert im.width <= 960 and path.stat().st_size < 200000
            pixels = np.asarray(im.convert("RGB"))
            # Verify column order and both sides of the exchange in the emitted image.
            for row in [183, 408]:
                np.testing.assert_array_equal(pixels[row, 356], pixels[row + 106, 568])
                np.testing.assert_array_equal(pixels[row + 106, 356], pixels[row, 568])
                assert (pixels[row, 356] != pixels[row, 568]).all()
                np.testing.assert_array_equal(pixels[row, 674], pixels[row + 106, 674])
                np.testing.assert_array_equal(pixels[row, 790], pixels[row + 106, 790])
    # A mismatch with the archived check must stop rendering.
    truth = {32: frames[idx, 1115]}
    for arm, key in (("Carry", "swap_clip_hash"), ("Single", "other_sq")):
        with np.load(tmp_path / f"probe/spare3001/{arm}_s1_120000.npz") as src:
            rec = dict(src)
        rec[key][0] += 1
        with pytest.raises(AssertionError):
            A.verified(StandIn(arm, 1), arm, pair, idx, rec, truth, [32])
