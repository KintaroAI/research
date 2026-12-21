"""Small independent fixtures for the paired text-video auditor."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import folio_check as A
from printed_read import read


def test_positions_and_heldout_history(monkeypatch):
    starts, origin = A.positions()
    assert starts.shape == origin.shape == (512,)
    np.testing.assert_array_equal(starts[::128], 384+np.arange(4)*1600)
    assert starts[8] == 6400+384+(8*37 % 384)
    np.testing.assert_array_equal(np.bincount(origin % 16), np.full(16, 32))
    # Keep a single row for each reveal phase, with a common first unseen byte.
    monkeypatch.setattr(A, "positions", lambda: (np.full(16, 384), origin[:16]))
    val = (np.arange(896) % A.BLANK).astype(np.uint8)
    for arm, w in A.ARMS.items():
        history, future, cells, truth, last = A.exam(val, arm)
        changed = val.copy()
        changed[384:] = (changed[384:]+1) % A.BLANK
        np.testing.assert_array_equal(A.exam(changed, arm)[0], history)
        assert (last == val[383]).all()
        np.testing.assert_array_equal(truth[0].ravel(), val[384:384+32*w])
        ids, clear = A.read_pixels(future, cells)
        assert clear.all()
        np.testing.assert_array_equal(ids, truth)
        if arm == "Char":
            assert cells[0, 0, 0] == 8
            np.testing.assert_array_equal(history[0, 0, :16, :16], A.LETTERS[val[360]])
            assert (history[0, 0, 16:] == A.BACKGROUND).all()
        else:
            np.testing.assert_array_equal(history[0, 0, :16, :16], A.LETTERS[val[0]])
            np.testing.assert_array_equal(history[0, -1, -16:, -16:], A.LETTERS[val[383]])


def test_train_episodes_keep_character_cursor_but_clear_display():
    train = (np.arange(968000) % A.BLANK).astype(np.uint8)
    a = A.episode(train, "Char", 1)
    b = A.episode(train, "Page", 95)
    np.testing.assert_array_equal(a[0, :16, :16], A.LETTERS[train[200500]])
    assert (a[0, 16:] == A.BACKGROUND).all()
    np.testing.assert_array_equal(b[-1, -16:, -16:], A.LETTERS[train[-1]])
    with pytest.raises(ValueError, match="outside split"):
        A.episode(train[:-1], "Page", 95)


def test_paper_ties_and_arbitrary_tiles():
    tiles = np.random.default_rng(239).integers(0, 256, (96, 16, 16), dtype=np.uint8)
    tiles[:66] = A.LETTERS
    # Exactly halfway from blank paper to the smallest punctuation glyph.
    ink = np.argwhere(A.LETTERS[A.ALPHABET.index(".")] == A.INK)
    tiles[66] = A.BACKGROUND
    y, x = ink[:len(ink)//2].T
    tiles[66, y, x] = A.INK
    ids, clear = A.identify(tiles)
    assert ids[66] == A.BLANK and not clear[66]
    frames = np.full((len(tiles), 64, 64), A.BACKGROUND, np.uint8)
    frames[:, :16, :16] = tiles
    expected = read(frames, np.zeros(len(tiles), int), 16)
    np.testing.assert_array_equal(ids, expected[0])
    np.testing.assert_array_equal(clear, expected[1])


def test_bigram_recursion_and_aggregate_axes():
    frequency, modes = A.chains(np.array([0, 1, 2, 0, 1, 2, 0], np.uint8))
    assert frequency == 0
    np.testing.assert_array_equal(modes[2], np.arange(512) % 3)
    assert modes[-1, 0] == frequency
    truth = np.full((2, 32, 16), A.ALPHABET.index("a"), np.uint8)
    truth[0, 0, :2] = [0, 1]
    answers, clear = truth.copy(), np.ones_like(truth, bool)
    answers[0, 0, 2] = A.BLANK
    clear[0, 0, 2] = False
    clear[1, 1, 0] = False
    rows = A.scores(truth, answers, clear)
    assert rows["characters"]["first_8"] == dict(
        total=16, correct=15, blank=1, clear=15, clear_correct=15, nonspace=14,
        nonspace_correct=13, nonspace_clear_correct=13)
    assert rows["characters"]["first_32"]["clear_correct"] == 62
    assert rows["frames"]["1"]["frame_correct"] == 1
    assert rows["frames"]["2"]["frame_correct"] == 2
    assert rows["frames"]["2"]["frame_clear_correct"] == 1
    assert rows["frames"]["first_8"]["total"] == 256
    assert rows["frames"]["first_8"]["frame_clear"] == 14


def test_reject_changed_training_starts_and_episode_hash(tmp_path, monkeypatch):
    folder = tmp_path / "Char"
    folder.mkdir()
    model = SimpleNamespace(cfg={"clip": 4})
    info = dict(arm="Char", seed=1, width=1, offset=200000, frames=48000, base_sha256=A.SHA256,
                initial_sha256=A.INITIAL, history_sha256="exam", model=model.cfg, parameters=A.PARAMETERS,
                saves=A.SAVES, lr=.00003)
    (folder/"info.json").write_text(json.dumps(info))
    monkeypatch.setattr(A, "episode", lambda train, arm, k: np.full((500, 1), k, np.uint8))
    starts = np.flatnonzero(np.arange(48000) % 500 < 469)
    losses = np.ones((45024, 2), np.float32)
    hashes = np.array([list(hashlib.sha256(bytes([k])*500).digest()) for k in range(96)], np.uint8)

    def check():
        np.savez(folder/"training.npz", starts=starts, losses=losses, sha256=hashes)
        return A.training(folder, None, model, "exam")

    prefixes, probes = check()
    assert prefixes[0] == hashlib.sha256(b"").hexdigest()
    assert prefixes[3000] == hashlib.sha256(np.arange(6, dtype=np.uint8).repeat(500)).hexdigest()
    assert set(probes) == {0, 3000, 12000, 24000}
    assert probes[3000][0].shape == (32, 1) and (probes[3000][0] == 6).all()
    starts[469] -= 1
    with pytest.raises(AssertionError):
        check()
    starts[469] += 1
    hashes[2, 0] ^= 1
    with pytest.raises(ValueError, match="changed episode"):
        check()


def test_checkpoint_clocks_and_moments(tmp_path, monkeypatch):
    folder = tmp_path / "Page"
    folder.mkdir()
    weights = torch.arange(4, dtype=torch.float32)
    monkeypatch.setattr(A, "PARAMETERS", 4)
    monkeypatch.setattr(A, "INITIAL", A.digest(weights.numpy()))
    state = dict(weights=weights, tick=0, updates=0, arm="Page", seed=1, input_sha256="prefix",
                 base_sha256=A.SHA256, moments=torch.zeros((2, 4)))
    torch.save(state, folder / "0.pt")
    _, hashes = A.checkpoint(folder, 0, "prefix", None)
    state.update(tick=3000, updates=2814, weights=weights+1, moments=torch.ones((2, 4)))
    path = folder / "3000.pt"
    torch.save(state, path)
    A.checkpoint(folder, 3000, "prefix", hashes)
    with pytest.raises(ValueError, match="prefix"):
        A.checkpoint(folder, 3000, "changed", hashes)
    torch.save(dict(state, updates=2815), path)
    with pytest.raises(ValueError, match="clock"):
        A.checkpoint(folder, 3000, "prefix", hashes)
    state["moments"][1, 0] = -1
    torch.save(state, path)
    with pytest.raises(ValueError, match="moments"):
        A.checkpoint(folder, 3000, "prefix", hashes)
