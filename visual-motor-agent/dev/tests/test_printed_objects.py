"""Task 00234. Reconstruction inputs, detector eligibility and recording weighting."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import printed_objects as A
import printed_train


class Identity(torch.nn.Module):
    clip, block = 4, 8
    cfg = {"perturb": "mask"}

    def __init__(self):
        super().__init__()
        self.seen = []

    def codes(self, frames):
        assert frames.device.type == "cpu" and not torch.is_grad_enabled()
        self.seen.append(frames.numpy())
        return frames.float()/255

    def paint(self, codes):
        return codes


def test_exact_target_clips_and_eligibility(monkeypatch):
    model = Identity().eval()
    frames = np.broadcast_to(np.arange(180, dtype=np.uint8).reshape(2, 90, 1, 1), (2, 90, 64, 64))
    e, s = np.arange(67) % 2, np.arange(67) % 32 + 24
    exam = SimpleNamespace(frames=frames, regular=lambda: (e, s))

    def read(actual, copies, before, images):
        assert actual is exam
        np.testing.assert_array_equal(copies, e)
        np.testing.assert_array_equal(before, s+15)
        np.testing.assert_array_equal(images[:, 0], frames[e, s+16])
        # One unavailable ball, one outside the radius, one missing and 64 on the boundary.
        dist = np.full((1, len(e), 1), 2.)
        dist[0, :3, 0] = [np.nan, 3., 0.]
        found = np.ones_like(dist, dtype=bool)
        found[0, 2] = False
        return dist, found, ["ball"]

    monkeypatch.setattr(A.E.W, "read_things", read)
    rows = A.score({"Original": None, "Replay": model}, exam, "ball")
    np.testing.assert_array_equal(np.concatenate(model.seen),
                                  frames[e[:, None], s[:, None]+np.arange(13, 17)])
    assert rows["Original"] == rows["Replay"]
    row = rows["Replay"]
    assert (row["n"], row["hits"], row["held"], row["lost"]) == (66, 64, 64/66, 1/66)


@pytest.mark.parametrize("bad", ["training", "grad", "clip"])
def test_frozen_four_frame_codec_only(bad):
    model = Identity().eval()
    if bad == "training":
        model.train()
    elif bad == "grad":
        model.weight = torch.nn.Parameter(torch.zeros(1))
    else:
        model.clip = 8
    exam = SimpleNamespace(frames=np.zeros((1, 17, 64, 64), np.uint8),
                           regular=lambda: (np.array([0]), np.array([0])))
    with pytest.raises(ValueError, match="frozen"):
        A.score({"Replay": model}, exam, "food")
    assert not model.seen


def test_recording_and_origin_match_shared(tmp_path, monkeypatch):
    e, s = np.arange(256) % 16, np.arange(256)
    exam = SimpleNamespace(seed=1001, regular=lambda: (e, s), frames=np.zeros(8, np.uint8))
    monkeypatch.setattr(A.E, "exam_for", lambda env, name: exam)
    path = tmp_path / "exams" / "court" / "work" / "Shared_s1_240000"
    path.parent.mkdir(parents=True)
    path.with_suffix(".json").write_text(json.dumps(dict(seed=1001, frames=A.E.fingerprint(exam))))
    np.savez(path, e=e, s=s)
    assert A.recording(tmp_path, "court", "work") is exam
    np.savez(path, e=e, s=s+1)
    with pytest.raises(AssertionError):
        A.recording(tmp_path, "court", "work")
    exam.frames[0] = 1
    with pytest.raises(ValueError, match="recording"):
        A.recording(tmp_path, "court", "work")


def test_equal_recording_means_and_both_objects_required():
    def rows(hits):
        return {str(seed): dict(n=n, hits=h, held=h/n, lost=1-h/n)
                for seed, h, n in zip(A.OPEN, (hits, 100, 100, 100), (10, 100, 100, 100), strict=True)}

    report = A.summarize(dict(ball=rows(6), food=rows(10)))
    assert report["ball"]["held"] == .9 and report["ball"]["lost"] == .1
    assert report["objects_pass"]
    for kind in ("food", "ball"):
        scores = dict(ball=rows(10), food=rows(10))
        scores[kind] = rows(5)
        assert not A.summarize(scores)["objects_pass"]
        del scores[kind]["3003"]
        with pytest.raises(ValueError, match="four"):
            A.summarize(scores)


def test_complete_report_frozen_cpu_loads(tmp_path, monkeypatch):
    previous, shared = tmp_path / "previous", tmp_path / "shared"
    calls, exams = [], []

    def dense(root, arm, seed, device):
        assert (root, arm, device) == (previous, "Solo", "cpu")
        calls.append(f"Dense_s{seed}")
        return Identity().eval(), None, None, "digest"

    def old(path, device):
        assert path.parent.parent == shared and path.name == "ckpt_00240000.pt" and device == "cpu"
        calls.append(path.parent.name)
        return Identity()

    def new(out, tick, device):
        assert out == tmp_path and device == "cpu"
        calls.append(f"Learned_{tick}")
        return Identity().eval()

    def recording(root, domain, name):
        assert root == shared
        return domain, A.E.EXAMS[name]

    def score(models, exam, kind):
        assert A.TARGETS[exam[0]] == kind
        exams.append(exam)
        assert models["Original"] is None
        return {k: dict(n=20, hits=19, held=.95, lost=.05) for k in models}

    monkeypatch.setattr(A.P, "initial", dense)
    monkeypatch.setattr(A.regular_wm, "load", old)
    monkeypatch.setattr(printed_train, "load", new)
    monkeypatch.setattr(A, "recording", recording)
    monkeypatch.setattr(A, "score", score)
    A.main(previous, shared, tmp_path)
    data = json.loads((tmp_path / "objects.json").read_text())
    assert calls == ["Dense_s1", "Shared_s1", "Dense_s2", "Shared_s2",
                     "Learned_10000", "Learned_20000", "Learned_30000", "Learned_40000"]
    assert exams == [(d, s) for d in ("court", "discs") for s in (1001, 3001, 3002, 3003)]
    assert set(data["scores"]) == {"Original", *calls}
    assert data["scores"]["Learned_40000"]["food"]["recordings"]["3003"]["hits"] == 19
    assert all(row["objects_pass"] for row in data["scores"].values())
