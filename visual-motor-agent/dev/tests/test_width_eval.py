"""Task 00236. Byte-level edge examples, matched clips, transfer isolation and width choice."""
import hashlib
import json
from math import sqrt
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import width_eval as A


def test_pair_threshold_multiplicity_and_signed_contrast():
    # Three edges qualify. The vertical pair at column zero differs by just 31.
    x = np.array([[[10, 42], [41, 80]]], np.uint8)
    y = np.array([[[20, 40], [40, 50]]], np.uint8)
    actual = A.edges(x, y)
    assert actual == dict(frames=1, clips=None, pixels=4, sse=1005, pairs=3, edge_pixels=6,
                          edge_sse=104+901+904, aligned=40, contrast=32+39+38,
                          rmse=sqrt(1005/4), edge_rmse=sqrt(1909/6), contrast_pct=100*40/109)
    assert A.edges(x, 255-y)["contrast_pct"] == -actual["contrast_pct"]
    assert A.edges(x, 2*x)["contrast_pct"] == 200
    assert A.edges(x, x)["contrast_pct"] == 100
    assert A.edges(x, x)["edge_rmse"] == 0
    with pytest.raises(ValueError, match="byte"):
        A.edges(x, x.astype(float))


def test_large_integer_sums_and_pooling_without_temporal_edges():
    # Every neighbor changes, all predictions are reversed, and SSE exceeds 32 bits.
    grid = (np.indices((64, 64)).sum(0) % 2 * 255).astype(np.uint8)
    frames = np.broadcast_to(grid, (257, 64, 64))
    row = A.edge_counts(frames, 255-frames)
    pairs = 2*257*64*63
    assert row["sse"] == frames.size*255**2 and row["edge_sse"] == 2*pairs*255**2
    assert row["aligned"] == -pairs*255 and row["contrast"] == pairs*255
    flat = np.full((3, 64, 64), 200, np.uint8)
    result = A.pool([row, A.edge_counts(flat, flat)])
    assert result["clips"] == 65 and result["edge_rmse"] == 255 and result["contrast_pct"] == -100
    assert result["rmse"] == sqrt(257*255**2/260)
    with pytest.raises(ValueError, match="No reference edges"):
        A.edges(flat, flat)


def test_only_passing_models_and_inclusive_ten_percent_threshold():
    widths = {str(w): dict(passed=w != 16, mean_edge_rmse=x)
              for w, x in ((16, 8.), (32, 11.), (64, 10.), (128, 10.))}
    assert A.decision(widths) == dict(passing=[32, 64, 128], best=64, within_10pct=[32, 64, 128],
                                     recommended=32)
    widths["32"]["mean_edge_rmse"] += .00001
    assert A.decision(widths)["recommended"] == 64
    for row in widths.values():
        row["passed"] = False
    assert A.decision(widths) == dict(passing=[], best=None, within_10pct=[], recommended=None)


class Replay(torch.nn.Module):
    clip, grid = 4, 4

    def __init__(self, width, invert=False):
        super().__init__()
        self.cfg = {"code": width}
        self.bias = torch.nn.Parameter(torch.zeros(width), requires_grad=False)
        self.invert = invert
        self.eval()

    def codes(self, frames):
        assert frames.device.type == "cpu" and not torch.is_grad_enabled()
        return frames.float()/255

    def paint(self, codes):
        return 1-codes if self.invert else codes


def recording():
    frames = np.broadcast_to(np.arange(160, dtype=np.uint8).reshape(2, 80, 1, 1), (2, 80, 64, 64)).copy()
    frames[:, :, :, 32:] += 64
    copies, starts = np.array([1, 0]), np.array([29, 45])
    return SimpleNamespace(frames=frames, regular=lambda: (copies, starts))


def test_actual_clips_and_final_frame_detector(monkeypatch):
    exam = recording()
    e, s = exam.regular()
    np.testing.assert_array_equal(A.target(exam)[:, 0, 0], [122, 123, 124, 125, 58, 59, 60, 61])
    seen = []

    def detector(actual, copies, starts, frames, kind):
        assert actual is exam
        np.testing.assert_array_equal(copies, e)
        np.testing.assert_array_equal(starts, s)
        np.testing.assert_array_equal(frames, exam.frames[e, s+16])
        seen.append(kind)
        return dict(n=2, held=1., lost=0., pictures=2)

    monkeypatch.setattr(A.O, "recording", lambda *args: exam)
    monkeypatch.setattr(A.O, "measure", detector)
    objects, worlds = A.moving({16: Replay(16)}, None)
    assert seen == ["ball"]*4+["food"]*4 and objects[16]["objects_pass"]
    assert all(world["clips"] == 8 and world["pairs"] == 32*64 and world["rmse"] == 0
               for world in worlds[16].values())


def test_transfer_uses_dense_reference_and_matched_square_samples(tmp_path, monkeypatch):
    exam = recording()
    dense = tmp_path / "Dense_s1"
    dense.mkdir()
    exam.regular = lambda: (np.arange(128) % 2, np.arange(128) % 60)
    mark = hashlib.sha256(exam.frames).hexdigest()
    (dense / "exam.json").write_text(json.dumps(dict(inputs=["a", "b", "c", mark])))

    def original(root, condition, seed, device):
        assert (root, condition, seed, device) == (tmp_path, "Solo", 1, "cpu")
        return Replay(64, True), None, None, "source"

    def square(seed, perm):
        assert (seed, perm) == (1001, 3)
        return exam

    monkeypatch.setattr(A.P, "initial", original)
    monkeypatch.setattr(A.squares, "exam", square)
    report = A.transfer({32: Replay(32)}, tmp_path)
    assert report["scores"]["Dense_s1"]["contrast_pct"] == -100
    assert report["scores"]["32"]["clips"] == 128 and report["scores"]["32"]["contrast_pct"] == 100
    exam.frames[0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match="transfer"):
        A.transfer({32: Replay(32)}, tmp_path)


def test_frozen_report_replays_reference_and_checkpoints(tmp_path, monkeypatch):
    vision, out = tmp_path / "vision", tmp_path / "output"
    models = {w: Replay(w) for w in A.W.WIDTHS}
    starts = np.arange(12).reshape(2, 3, 2)
    monkeypatch.setattr(A.W.P, "draws", lambda: starts)
    for w, model in models.items():
        folder = vision if w == 64 else out/f"W{w}"
        folder.mkdir(parents=True)
        np.save(folder/"starts.npy", starts)
        info = dict(seed=1, cell=16, domains=A.DOMAINS, parameters=w, model=model.cfg,
                    frames=A.W.P.HASHES, starts=A.W.P.digest(starts))
        (folder/"vision.json").write_text(json.dumps(info))
        (folder/"vision_40000.pt").write_bytes(bytes([w]))

    def load(source, path, w, tick, device):
        assert (source, path, tick, device) == (vision, out, 40000, "cpu")
        return models[w]

    def check(model, cell, train):
        assert cell == 16 and len(train) == 4096
        n = 94 if model is models[16] else 95
        row = dict(total=100, correct=n, clear_correct=86, clear=90)
        return dict(codec_paper_false_marks=0, balanced=dict(total=row), prose=dict(total=row)), None

    train = (np.arange(4096) % 65).astype(np.uint8)
    monkeypatch.setattr(A.W, "load", load)
    monkeypatch.setattr(A.P, "corpus", lambda split, path: train if split == "train" else None)
    monkeypatch.setattr(A.P, "check", check)
    expected = dict(check(models[64], 16, train)[0], text_pass=True,
                    codec=hashlib.sha256(bytes([64])).hexdigest())
    (vision/"letters.json").write_text(json.dumps(dict(checkpoints={"40000": expected})))
    records = {w: dict(objects_pass=w != 128) for w in models}
    (vision/"objects.json").write_text(json.dumps(dict(scores={"Learned_40000": records[64]})))
    motion = {w: {k: dict(edge_rmse=3.) for k in ("court", "discs")} for w in models}
    monkeypatch.setattr(A, "moving", lambda *args: (records, motion))
    monkeypatch.setattr(A, "transfer", lambda *args: dict(scores={"32": dict(edge_rmse=100.)}))
    A.main(vision, out, None, None, None)
    data = json.loads((out/"width.json").read_text())
    assert data["decision"] == dict(passing=[32, 64], best=32, within_10pct=[32, 64], recommended=32)
    for w in models:
        row = data["widths"][str(w)]
        assert row["code_bytes"] == 64*w and row["parameters"] == w
        assert row["mean_edge_rmse"] == 2 and row["edges"]["text"]["clips"] == 1024
        assert row["text"]["prose"]["clear_accuracy"] == .86
    with pytest.raises(ValueError, match="reproduce"):
        A.check_reference(vision, dict(objects_pass=False), expected)
    np.save(out/"W32"/"starts.npy", starts+1)
    with pytest.raises(AssertionError):
        A.training(models, vision, out)
