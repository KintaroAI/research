import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import dream_check as D


class Next:
    def __init__(self, first):
        self.first = first
        self.seen = []

    def ahead_block(self, history):
        self.seen.append(history.flatten().tolist())
        return torch.tensor([[self.first, self.first+1]], dtype=torch.float32)


def test_four_generated_blocks_and_first_sample(tmp_path):
    teacher, student = Next(1), Next(0)
    cue = np.zeros((24, 64, 64), np.uint8)
    generated = np.broadcast_to(np.repeat(np.arange(7, 15, dtype=np.uint8), 4)[:, None, None],
                                (32, 64, 64))
    sample = tmp_path/"sample.npz"
    np.savez(sample, cue=cue, generated=generated)
    model = SimpleNamespace(
        predictor=student, codes=lambda x: torch.arange(1., 7.)[None],
        paint=lambda z: (z.repeat_interleave(4, 1)/255)[:, :, None, None].expand(-1, -1, 64, 64))
    expected = [1., 1./255**2]
    D.rehearsal(model, teacher, cue, expected, "latent", sample)
    assert teacher.seen == [list(range(i, i+6)) for i in (1, 3, 5, 7)]
    assert student.seen == [list(range(7, 13))]
    np.savez(sample, cue=cue, generated=np.zeros_like(generated))
    with pytest.raises(ValueError, match="teacher prediction"):
        D.rehearsal(model, teacher, cue, expected, "latent", sample)
    with pytest.raises(AssertionError):
        D.rehearsal(model, teacher, cue, [0., 0.], "latent")


def test_infer_last_interval_and_allow_collisions():
    # The two most recent changes were five frames apart. Earlier gaps differ.
    cue = np.zeros((24, 4, 4), dtype=np.uint8)
    cue[2:16] = 1
    cue[16:21] = 3
    cue[21:] = np.kron(np.array([[100, 0], [240, 45]]), np.ones((2, 2)))
    output = torch.zeros((1, 8, 4, 4))
    output[0, 4] = torch.kron(torch.tensor([[3., 4.], [94., 235.]]), torch.ones((2, 2)))/255.
    teacher = Next(1)
    model = SimpleNamespace(cfg=dict(tokens=4, block=8),
                            codes=lambda x: torch.zeros(1, 6), paint=lambda z: output)
    got = D.fragment_map(model, teacher, cue)
    np.testing.assert_array_equal(got, np.array([5, 1, 1, 0, 2], np.int64), strict=True)
    assert len(teacher.seen) == 1
    with pytest.raises(ValueError, match="horizon"):
        D.fragment_map(model, teacher, cue[:20])
    with pytest.raises(ValueError, match="two changes"):
        D.fragment_map(model, teacher, cue[:16])


@pytest.mark.parametrize("age", range(5))
def test_compose_map_from_latest_image_and_observed_phase(age, tmp_path, monkeypatch):
    cue = np.zeros((24, 2, 2), dtype=np.uint8)
    cue[-age-1:] = [[50, 70], [20, 200]]
    motion = np.array([5, 1, 2, 0, 2], np.int64)
    result = D.fragments(cue, motion)
    for f in range(1, 33):
        source = np.arange(4)
        for _ in range((age+f)//5):
            source = motion[1:][source]
        np.testing.assert_array_equal(result[f-1], cue[-1].ravel()[source].reshape(2, 2), strict=True)
    sample = tmp_path/"sample.npz"
    np.savez(sample, cue=cue, generated=result)
    checked = []
    monkeypatch.setattr(D.C.F, "loss_probe", lambda model, pixels, expected: checked.append(pixels))
    D.rehearsal(None, None, cue, (1., 1.), "fragments", sample, motion)
    np.testing.assert_array_equal(checked[0], result, strict=True)
    result[0, 0, 0] += 1
    np.savez(sample, cue=cue, generated=result)
    with pytest.raises(AssertionError):
        D.rehearsal(None, None, cue, (1., 1.), "fragments", sample, motion)


@pytest.mark.parametrize("method", ["latent", "fragments"])
def test_d_only_training_and_clock(tmp_path, monkeypatch, method):
    model = SimpleNamespace(cfg={}, predictor=torch.nn.Linear(1, 1, bias=False))
    meta = dict(mode="Pixels", seed=1, prior_updates=900480, source={}, model={},
                base_sha256=D.C.F.SHA256, lr=7.5e-6, stride=4, method=method,
                device="NVIDIA GeForce RTX 3090", saves=D.J.TIMES, torch="test", cuda="test")
    for t in D.J.TIMES:
        (tmp_path/f"{t}.pt").touch()
        (tmp_path/f"{t}.npz").touch()
    (tmp_path/"sample.npz").touch()
    (tmp_path/"info.json").write_text(json.dumps(meta))
    hashes = np.stack([np.frombuffer(hashlib.sha256(bytes([i])*500).digest(), np.uint8)
                       for i in range(48)])
    losses = np.arange(28140, dtype=np.float32)[:, None].repeat(2, axis=1)
    np.savez(tmp_path/"training.npz", sha256=hashes, losses=losses)

    def episode(rule, i, tape):
        assert rule == "D" and tape is None
        return np.full(500, i, np.uint8)

    def checkpoint(folder, mode, t, prior, digest, previous):
        ep = t//500
        assert digest == hashlib.sha256(hashes[:ep]).hexdigest()
        assert prior == 900480 + len(range(0, 469*ep, 4))
        return torch.tensor([float(ep)]), None

    probes = []
    calls = []

    def fragment_map(model, teacher, cue):
        assert len(cue) == 24
        calls.append(int(cue[0]))
        return np.array([7, *(np.arange(16)+cue[0]) % 16], dtype=np.int64)

    if method == "fragments":
        (tmp_path/"maps").mkdir()
        for ep in range(48):
            np.save(tmp_path/"maps"/f"{ep}.npy", np.r_[7, (np.arange(16)+ep) % 16])
    monkeypatch.setattr(D, "fragment_map", fragment_map)
    monkeypatch.setattr(D.B, "frames", episode)
    monkeypatch.setattr(D.R, "parent", lambda *args: ({}, dict(weights=torch.zeros(1))))
    monkeypatch.setattr(D.R, "initial", lambda *args: (torch.zeros(1), None, 900480))
    monkeypatch.setattr(D.C, "checkpoint", checkpoint)
    monkeypatch.setattr(D, "rehearsal", lambda m, t, cue, expected, *args:
                        probes.append((len(cue), cue[0], expected[0])))
    monkeypatch.setattr(D.C.F, "loss_probe", lambda m, window, expected:
                        probes.append((len(window), window[0], expected[0])))
    assert D.training(tmp_path, model, None, 4, 7.5e-6, method) == D.J.TIMES
    assert probes == [(24, 0, 0), (32, 1, 587), (32, 6, 3518), (24, 12, 7035), (24, 24, 14070)]
    assert calls == (list(range(48)) if method == "fragments" else [])
    if method == "fragments":
        np.save(tmp_path/"maps/47.npy", np.r_[7, np.arange(16)])
        with pytest.raises(AssertionError, match="episode 47"):
            D.training(tmp_path, model, None, 4, 7.5e-6, method)
    meta["replay_ids"] = []
    (tmp_path/"info.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="metadata"):
        D.metadata(tmp_path, model, {}, 4, 7.5e-6, method)
    np.savez(tmp_path/"training.npz", sha256=hashes, losses=losses, replay_sha256=hashes)
    with pytest.raises(ValueError, match="fields"):
        D.trace(tmp_path, 48, 4)


def test_confirmation_requires_empty_flag_only_on_extension(tmp_path):
    def reading(count):
        return dict(pct={}, pairs=dict(disagree=dict(both=count)),
                    D=dict(correct=11469), Discs=dict(food=dict(hits=922)))

    rows = {str(t): reading(8009) for t in D.J.TIMES}
    baseline = {t: {} for t in rows}
    report = dict(rows=rows, baseline=baseline, first_pass=None, confirmed=False)
    flag = tmp_path/"confirm.flag"
    D.decisions(tmp_path, rows, baseline, report)
    flag.touch()
    with pytest.raises(ValueError, match="without a pass"):
        D.decisions(tmp_path, rows, baseline, report)
    rows["24000"] = rows["48000"] = reading(8010)
    baseline["48000"] = {}
    report.update(first_pass=24000, confirmed=True)
    D.decisions(tmp_path, rows, baseline, report)
    flag.write_text("pass")
    with pytest.raises(ValueError, match="nonempty"):
        D.decisions(tmp_path, rows, baseline, report)
