"""Synthetic CPU fixtures for the rotation and continuation checks."""
import hashlib
import json

import numpy as np
import pytest
import torch

import shift_check as C


def test_unseen_rotation_classes_and_time_offsets():
    boards = [C.episode(i, 1)[0] for i in range(204)] + list(C.grids())
    assert len(boards) == 332
    C.distinct(boards)
    with pytest.raises(ValueError, match="rotation"):
        C.distinct([boards[0], np.roll(boards[0], 1)])
    for direction, sign in (("left", -1), ("right", 1)):
        history, future, last, correct, opposite = C.exam(direction)
        np.testing.assert_array_equal(correct, np.roll(last, sign, axis=1))
        np.testing.assert_array_equal(opposite, np.roll(last, -sign, axis=1))
        for p in C.AGES:
            movie = np.concatenate((history[p], future[p]), axis=1)
            for t in range(-23, 9):
                expected = np.roll(last, sign*((t+p)//7), axis=1)
                np.testing.assert_array_equal(movie[:, t+23], expected)
            assert not (history[p] == correct[:, None]).any()
            assert (future[p, :, 6-p] == correct).all() and (future[p, :, 6] == correct).all()


def test_symbols_order_and_projection():
    frames = C.episode(1, 1)[None, 5:13]
    z = C.encode(frames)
    assert z.shape == (1, 2, 64, 4, 4)
    for t in range(8):
        for pos in range(16):
            y, x = divmod(pos, 4)
            channel = (t % 4)*16 + int(frames[0, t, pos])
            assert z[0, t//4, channel, y, x] == 1
    assert z.sum() == 8*16
    reconstructed, scores = C.decode(z)
    np.testing.assert_array_equal(scores.argmax(-1).numpy(), frames)
    np.testing.assert_array_equal((reconstructed*255).round().byte().numpy(), C.pixels(frames))
    average = torch.from_numpy(C.F.LETTERS[C.IDS]).float().mean(0)/255.
    base, _ = C.decode(z*0)
    torch.testing.assert_close(base[0, 0, :16, :16], average)
    extended, _ = C.decode(2*z)
    torch.testing.assert_close(extended, 2*reconstructed-base)
    assert extended.min() < 0 and extended.max() > 1


@pytest.mark.parametrize("continuing", [False, True])
def test_training_alignment_and_reversal(tmp_path, continuing):
    start, stop = (96, 204) if continuing else (0, 96)
    schedules = []
    for i in range(start, stop):
        board = np.random.default_rng([241, 1, i]).permutation(16).astype(np.uint8)
        sign = -1 if 96 <= i < 192 else 1
        steps = np.stack([np.roll(board, j*sign) for j in range(72)])
        schedules.append(steps[np.arange(500)//7])
    hashes = np.asarray([list(hashlib.sha256(ids).digest()) for ids in schedules], dtype=np.uint8)
    ticks = len(schedules)*500
    starts = np.flatnonzero(np.arange(ticks) % 500 <= 468)
    losses = np.ones((len(starts), 2), np.float32)

    def verify():
        np.savez(tmp_path / "training.npz", starts=starts, sha256=hashes, losses=losses)
        return C.training(tmp_path, continuing)

    stamp, probe = verify()
    assert stamp[ticks] == hashlib.sha256(np.stack(schedules)).hexdigest()
    if continuing:
        np.testing.assert_array_equal(probe[48000][0][7], np.roll(schedules[96][0], 1))
        np.testing.assert_array_equal(probe[0][0][7], np.roll(schedules[0][0], -1))
    hashes[-1, 0] ^= 1
    with pytest.raises(ValueError, match="training board"):
        verify()
    starts[469] -= 1
    with pytest.raises(AssertionError):
        verify()


def test_parent_requires_same_clock_weights_moments_and_pixels(tmp_path, monkeypatch):
    folder = tmp_path / "Run"
    folder.mkdir()
    monkeypatch.setattr(C.F, "PARAMETERS", 3)
    state = dict(tick=0, updates=45024, seed=1, mode="Symbols", base_sha256=C.F.SHA256,
                 input_sha256="prefix", weights=torch.ones(3), moments=torch.ones(2, 3))
    parent = tuple(C.F.digest(x.numpy()) for x in (state["weights"], *state["moments"]))

    def check():
        torch.save(state, folder / "0.pt")
        return C.checkpoint(folder, "Symbols", 0, 45024, "prefix", parent)

    assert check()[1] == parent
    state["moments"][0, 2] = 0
    with pytest.raises(ValueError, match="parent"):
        check()
    state["updates"] = 0
    with pytest.raises(ValueError, match="clock"):
        check()
    sample = dict(pixels=np.zeros(2, np.uint8), direct=np.zeros(2, np.int64))
    np.savez(folder / "right_forecast_48000.npz", **sample)
    np.savez(folder / "right_forecast_0.npz", **sample)
    C.same_parent(folder, tmp_path)
    sample["direct"][0] = 1
    np.savez(folder / "right_forecast_0.npz", **sample)
    with pytest.raises(AssertionError):
        C.same_parent(folder, tmp_path)


def test_reading_masks_do_not_reward_a_copied_page():
    _, future, last, moved, reverse = C.exam("right")
    copy = np.broadcast_to(C.IDS[last], (7, 8, 128, 16)).transpose(0, 2, 1, 3)
    initial = {"external": copy[:, :, 6], "direct": copy[:, :, 6]}
    ids = C.IDS[future]
    clear = np.ones_like(ids, bool)
    clear[3, 2, 6, 0] = False
    answers = dict(external=(ids, clear), direct=(ids, None))
    result = C.summary(ids, C.IDS[last], C.IDS[reverse], answers, initial)
    n = 7*128*16
    assert result["plus7"]["external"]["correct"] == n
    assert result["plus7"]["external"]["clear_correct"] == n-1
    assert result["plus7"]["external"]["frame_clear_correct"] == 7*128-1
    assert result["plus7"]["direct"]["opposite"] == 0
    assert result["onset"]["external"]["clear_correct"] == n
    assert result["paired"]["direct"] == dict(both=0, gained=n, lost=0, neither=0)
    assert result["plus1"]["external"]["previous"] == 6*128*16
    assert result["ages"]["6"]["plus1"]["external"]["previous"] == 0
    assert "clear" not in result["onset"]["direct"]


def test_cross_interface_pairing_and_immutable_comparison(tmp_path):
    first = np.zeros((7, 2, 16), bool)
    second = np.ones_like(first)
    first[:, 0] = True
    second[:, 0, :2] = False
    result = C.matched((first, first), (second, second))
    assert result["correct"] == dict(both=98, pixels_only=14, symbols_only=112, neither=0)
    assert result["ages"]["0"]["frame_correct"] == dict(both=0, pixels_only=1, symbols_only=1, neither=0)
    assert C.advantage(result) == "Symbols"
    assert C.advantage(C.matched((second, second), (first, first))) == "Pixels"
    assert C.advantage(C.matched((first, first), (second, first))) is None
    path = tmp_path / "comparison.json"
    args = (path, dict.fromkeys(C.F.SAVES, (first, first)), dict.fromkeys(C.F.SAVES, (second, second)),
            dict(Pixels=False, Symbols=True))
    C.comparison(*args)
    C.comparison(*args)
    assert json.loads(path.read_text())["results"]["48000"] == result
    path.write_text("{}")
    with pytest.raises(ValueError, match="comparison"):
        C.comparison(*args)
    assert path.read_text() == "{}"


def test_acquisition_uses_both_margins_and_strongest_control():
    def counts(correct, clear):
        return {"plus7": {"external": dict(total=1600, correct=correct, clear_correct=clear)}}

    rows = dict(copy=counts(0, 0), forecast_0=counts(80, 10), forecast_48000=counts(260, 42))
    assert C.acquired(rows)
    rows["forecast_48000"] = counts(259, 42)
    assert not C.acquired(rows)
    rows["forecast_48000"] = counts(260, 41)
    assert not C.acquired(rows)
    rows["forecast_0"] = counts(105, 9)
    assert not C.acquired(rows)
    rows["forecast_48000"] = counts(265, 41)
    assert C.acquired(rows)
