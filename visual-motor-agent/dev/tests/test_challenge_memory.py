"""Frozen memory probes on synthetic CPU recordings and byte images."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

import challenge_eval as A
import challenge_memory as D


class Codec:
    def codes(self, frames):
        assert frames.shape[1] == 24
        return frames[:, 3::4, None].float()/255.

    def paint(self, codes):
        return codes[:, :, 0].repeat_interleave(4, dim=1)


class Shift(nn.Module):
    def __init__(self, offset=0):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([float(offset)]))

    def ahead_block(self, history):
        last = history[:, -1:]
        return (last.roll(int(self.weight.item()), -1)-last).expand(-1, 2, -1, -1, -1)


def exam(seed, perm):
    # Identical histories. After observation 23, one copy stays still and one moves.
    frames = np.full((2, 56, 64, 64), 20, np.uint8)
    xy = np.tile([[10, 12], [30, 40], [48, 18]], (2, 56, 1, 1))
    xy[1, 24:, :, 0] += 6
    visible = np.ones((2, 56, 3))
    visible[1, 39, 1] = .25
    for i, t in ((0, 0), (1, 0), (1, 24)):
        for j, (x, y) in enumerate(xy[i, t]):
            frames[i, t, y-3:y+4, x-3:x+4] = D.E.W.COLORS[D.E.W.PERMS[perm][j]]
    frames[0, 1:] = frames[0, 0]
    frames[1, 1:24] = frames[1, 0]
    frames[1, 25:] = frames[1, 24]
    return SimpleNamespace(frames=frames, seed=seed, perm=perm, xy=xy, visible=visible,
                           regular=lambda: (np.arange(2), np.array([23, 23])))


def test_two_blocks_match_regular_prediction_and_each_id_rolls_alone():
    history = Codec().codes(torch.from_numpy(A.E.observed(exam(1001, 0))))
    for offset in (0, 1, 3):
        solo = D.predict16(Codec(), [Shift(offset)], history)
        reference = A.predict(Codec(), [Shift(offset) for _ in range(3)], history)
        torch.testing.assert_close(solo, reference[:, 15], atol=0, rtol=0)
        torch.testing.assert_close(solo, history[:, -1, 0].roll(2*offset, -1).mul(255).round().byte())
    team = [Shift(-2), Shift(1), Shift(3)]
    torch.testing.assert_close(D.predict16(Codec(), team, history), A.predict(Codec(), team, history)[:, 15])
    with pytest.raises(ValueError):
        D.predict16(Codec(), team[:2], history)


def test_recount_against_full_detector_and_varying_membership(tmp_path, monkeypatch):
    monkeypatch.setattr(A.E.W, "exam", exam)
    monkeypatch.setattr(A.T, "STARTS", 2)
    monkeypatch.setattr(A.M, "initial", lambda *args: (Codec(), Shift(), None, "base"))
    exams = [exam(r, p) for r in D.E.W.OPEN_SEEDS for p in range(6)]
    dense = tmp_path / "Dense_s1"
    dense.mkdir()
    inputs = [D.E.T.C.T.digest(e.frames) for e in exams]
    (dense / "exam.json").write_text(json.dumps(dict(inputs=inputs)))
    folder = tmp_path / "Cold_s1"
    folder.mkdir()
    init = [0, 1, 19]
    np.savez(folder / "calibration.npz", errors=np.ones(20), selected=init)
    active = np.tile(np.uint8(init), (56280, 1))
    active[-1] = [2, 3, 4]
    np.savez(folder / "training_60000.npz", ids=active)
    for tick in (0, 60000):
        n = tick//500*469
        weights = torch.zeros(20, 1)
        if tick:
            weights[init] = 3
        chosen = torch.tensor(active[n-1].tolist() if tick else init)
        steps = torch.tensor(np.bincount(active[:n].ravel(), minlength=20))
        torch.save(dict(arm="Cold", seed=1, tick=tick, updates=n, base_sha256="base",
                        steps=steps, active=chosen, weights=weights), folder / f"{tick}.pt")
        D.evaluate(tmp_path, tmp_path, "Cold", 1, tick, device="cpu")
        D.evaluate(tmp_path, tmp_path, "Cold", 1, tick, verify=True, device="cpu")
        with np.load(folder / f"memory_{tick}.npz") as f:
            images = f["images"]
        assert images.shape == (21, 4, 3, 2, 64, 64) and images.dtype == np.uint8
        ref = []
        for e in exams:
            history = Codec().codes(torch.from_numpy(D.E.observed(e)))
            result = A.predict(Codec(), [Shift(weights[i]) for i in chosen], history)
            ref.append(result[:, [7, 15, 31]].numpy())
        A.archive(folder / f"forecast_{tick}.npz", ref, exams, False)
    centers, valid = D.targets(tmp_path, 1)
    assert centers.shape == (4, 3, 2, 3, 2)
    assert valid.sum() == 60
    row, _ = D.run(folder, 1, 60000, centers, valid)
    last = row["by_save"]["60000"]
    assert last["updates"][19] == 56279 and last["unused"] == list(range(5, 19))
    for g, repetitions in (("first", 4), ("later", 8)):
        data = last[g]
        assert data["individual"]["drop_ids"] == init
        assert data["individual"]["mean_drop"] == pytest.approx(.2*3/20)
        team = data["trio"]
        assert [team["start"], team["fixed"], team["selected"]] == pytest.approx([.6, .4, .6])
        assert [team["weight_change"], team["selection_change"], team["total_change"]] == pytest.approx([-.2, .2, 0])
        assert team["fixed_turnover"]["lost"] == 3*repetitions
        assert team["fixed_turnover"]["gained"] == 2*repetitions
        assert team["selected_turnover"]["retained"] == 3*repetitions
    with np.load(folder / "memory_60000.npz") as f:
        corrupt = dict(f)
    corrupt["images"][6, 1, 2, 1, 15, 10] ^= 1
    np.savez(folder / "memory_60000.npz", **corrupt)
    with pytest.raises(AssertionError):
        D.evaluate(tmp_path, tmp_path, "Cold", 1, 60000, verify=True, device="cpu")


def test_equal_recording_weight_despite_different_target_counts():
    valid = np.ones((2, 1, 1, 3), bool)
    valid[0, 0, 0, 1:] = False
    start = np.broadcast_to(valid, (22, *valid.shape)).copy()
    end = start.copy()
    end[:, 0] = False
    result = D.group(start, end, valid)
    assert result["individual"]["mean_score"] == .5
    assert result["individual"]["drop_2pp"] == 20
    assert result["trio"]["fixed_turnover"]["lost"] == 1
    assert result["trio"]["fixed_turnover"]["retained"] == 3
