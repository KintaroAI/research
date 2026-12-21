"""Synthetic fixtures for the seven-tick page audit."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

import held_check as A


def test_training_cadence_crosses_episode_boundaries():
    train = np.zeros(309728, np.uint8)
    train[200000:] = np.repeat(np.arange(6858) % 65, 16)
    frames = A.episodes(train)
    first, second = next(frames), next(frames)
    # Page 71 arrives at tick 497. Four of its ticks belong to the next episode.
    for chunk, code in ((first[497:], 71 % 65), (second[:4], 71 % 65), (second[4:11], 72 % 65)):
        assert np.all(chunk[:, :16, :16] == A.F.LETTERS[code])
    for end in frames:
        pass
    # 48000 = 6857 complete pages plus one final tick.
    assert np.all(end[-2, -16:, -16:] == A.F.LETTERS[6856 % 65])
    assert np.all(end[-1, -16:, -16:] == A.F.LETTERS[6857 % 65])
    with pytest.raises(ValueError, match="split"):
        next(A.episodes(train[:-1]))


def test_all_ages_and_future_isolation():
    text = (np.arange(2*7*16).reshape(2, 7, 16) % 65).astype(np.uint8)
    sample = np.array([0, 1])
    hashes, history, future = A.phase_inputs(text, sample)
    assert hashes["history_sha256"] == hashlib.sha256(history).hexdigest()
    assert hashes["future_sha256"] == hashlib.sha256(future).hexdigest()
    for age in range(7):
        visible = np.repeat(np.arange(7), 7)[5+age:37+age]
        np.testing.assert_array_equal(A.phase_indices(age), visible)
        assert np.all(history[age, :, -1] == A.pages(text[:, 4]))
        assert np.all(future[age, :, 6-age] == A.pages(text[:, 5]))
        assert np.all(future[age, :, 6] == A.pages(text[:, 5]))
        assert np.all(future[age, :, 0] == A.pages(text[:, 4+(age == 6)]))
    text[:, 5:] = (text[:, 5:]+1) % 65
    hashes2, changed, _ = A.phase_inputs(text, sample)
    np.testing.assert_array_equal(changed, history)
    assert hashes["future_sha256"] != hashes2["future_sha256"]
    with pytest.raises(ValueError, match="age"):
        A.phase_indices(7)


def test_paired_outcomes_onset_and_persistence():
    last = np.full((2, 16), 3, np.uint8)
    target = last+1
    old = last.copy()
    old[:, :8] = target[:, :8]
    previous = old, np.ones_like(old, bool)
    predicted = np.full((7, 2, 8, 16), 4, np.uint8)
    for age in range(7):
        predicted[age, :, :6-age] = 3
    predicted[2, 0, 6, 0] = A.F.BLANK
    clear = predicted != A.F.BLANK
    result = A.table(last, target, previous, predicted, clear, 16)
    assert result["previous"]["correct"] == 16
    assert result["plus7"]["correct"] == 223
    assert result["plus7"]["frame_correct"] == 13
    assert result["plus7"]["mode_id"] == 4 and result["plus7"]["mode_count"] == 223
    assert result["plus1"]["correct"] == result["onset"]["clear_correct"] == 224
    assert result["paired"] == dict(both=111, new_only=112, old_only=1, neither=0)
    assert result["ages"]["2"]["paired"] == dict(both=15, new_only=16, old_only=1, neither=0)
    assert result["ages"]["6"]["plus1"] == result["ages"]["6"]["onset"]
    short = A.table(last, target, previous, predicted, clear, 8)
    assert "frame_total" not in short["plus7"]
    assert short["paired"] == dict(both=111, new_only=0, old_only=1, neither=0)
    predicted[:] = 3
    copy = A.table(last, target, previous, predicted, clear, 16)
    assert copy["plus1"]["correct"] == 6*32 and copy["onset"]["correct"] == 0


def test_tampered_training_hash_and_reset(tmp_path, monkeypatch):
    model = SimpleNamespace(cfg={"clip": 4})
    info = dict(arm="Hold7", seed=1, width=16, hold=7, offset=200000, frames=48000,
                base_sha256=A.F.SHA256, initial_sha256=A.F.INITIAL, history_sha256="h", lr=3e-5,
                model=model.cfg, parameters=A.F.PARAMETERS, saves=A.F.SAVES)
    (tmp_path / "info.json").write_text(json.dumps(info))
    stream = (np.arange(48000)//7 % 65).astype(np.uint8).reshape(96, 500)
    monkeypatch.setattr(A, "episodes", lambda _: stream)
    hashes = np.array([list(hashlib.sha256(x).digest()) for x in stream], np.uint8)
    starts = np.flatnonzero(np.arange(48000) % 500 < 469)

    def run():
        np.savez(tmp_path / "training.npz", sha256=hashes, starts=starts, losses=np.ones((45024, 2), np.float32))
        return A.training(tmp_path, None, model, "h")

    stamps, probes = run()
    assert stamps[48000] == hashlib.sha256(stream).hexdigest()
    np.testing.assert_array_equal(probes[3000][0], stream[6, :32])
    hashes[3, 0] ^= 1
    with pytest.raises(ValueError, match="episode 3"):
        run()
    starts[469] = 469
    with pytest.raises(AssertionError):
        run()


def test_replay_separates_optical_and_forecast(monkeypatch):
    monkeypatch.setattr(A, "SAMPLE", [0, 1])

    class Model:
        @staticmethod
        def dream(x, length):
            assert x.shape[1] == 24 and length == 8
            return x[:, -8:]

        @staticmethod
        def codes(x):
            assert x.shape[1] == 8
            return x.float()/255

        @staticmethod
        def paint(x):
            return x

    past = np.zeros((7, 2, 24, 2, 2), np.uint8)
    targets = np.ones((7, 2, 8, 2, 2), np.uint8)
    assert A.replay(Model(), past, targets*0, False) == 0
    assert A.replay(Model(), targets, targets, True) == 0
    with pytest.raises(ValueError, match="RMSE"):
        A.replay(Model(), past, targets*100, False)
