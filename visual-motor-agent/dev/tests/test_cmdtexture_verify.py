"""Task 00455. Test independent texture statistics, pairing, archive and stability checks."""
import numpy as np
import pytest
import torch

import cmdtexture_verify as audit


def test_uniform_only_changes_selected_pixels_in_each_frame():
    codes = np.array(list("UDLRC"), "S1")
    off = np.full((5, 4, 64, 64), 48, np.uint8)
    refs = audit.references(off, off, codes)
    assert (off == 48).all()
    lit = refs["Uniform"]
    assert (lit != off).sum() == 5*4*64
    for i in range(5):
        assert (lit[i, :, 4:12, 8+i*10:16+i*10] == 181).all()
    for x, level in ((lit, 181), (off, 48)):
        p = audit.texture(x, codes)
        np.testing.assert_array_equal(p["square_mean"], level)
        assert not p["square_std"].any()
        assert not p["square_change"].any()


def test_texture_uses_schedule_not_winner_and_takes_unsigned_differences_safely():
    frames = np.zeros((1, 4, 64, 64), np.uint8)
    frames[:, :, 4:12, 8:16] = 255
    frames[:, 0, 4:12, 18:26] = 255
    frames[:, 2, 4:12, 18:22] = 200
    stats = audit.texture(frames, np.array([b"D"]))
    assert stats["square_mean"].item() == (255+100)/4
    assert stats["square_std"].item() == 100/4
    assert stats["square_change"].item() == pytest.approx((255+100+100)/3)
    with pytest.raises(ValueError, match="assigned"):
        audit.texture(frames, np.array([b"?"]))


def test_pairing_keeps_losses_and_wins_separate():
    uniform = np.array([True, False, True, False, True])
    speckled = np.array([True, True, False, False, False])
    assert audit.paired(uniform, speckled) == dict(both=1, win=2, loss=1, neither=1)


def test_gain_must_reach_five_percentage_points_of_792():
    data = dict(starts=np.arange(792), counts=np.repeat(np.arange(11), 72))
    b = np.zeros(792, bool)
    for gain in (39, 40):
        a = np.arange(792) < gain
        plans = {name: dict(endpoint=sel, uninterrupted=sel, strict=True)
                 for name, sel in (("Uniform", a), ("Speckled", b))}
        def row(n, win):
            result = dict(both=0, win=win, loss=0, neither=n-win)
            return dict(endpoint=result, uninterrupted=result)
        rows = dict(**row(792, gain), by_count={str(k): row(72, 0 if k else gain) for k in range(11)})
        assert audit.compare_pairs(rows, data, plans) == dict(gain=gain, improved=gain >= 40,
                                                            uninterrupted=True, commands=True)


def test_no_lit_examples_unlit_threshold_and_low_retention():
    board = np.ones((2, 100), bool)
    command = board.copy()
    good = dict(board=board, command=command)
    lit = np.zeros(100, bool)
    command[-1, 0] = False
    assert audit.stability(good, lit)["stable"]
    command[-1, 1] = False
    assert not audit.stability(good, lit)["unlit"]
    assert not audit.stability(good, ~lit)["commands"]
    board[-1, :2] = False
    assert not audit.stability(good, lit)["boards"]


def test_only_matched_archives_used_and_every_trace_step_checked(tmp_path):
    assert audit.archived_slice("Off", 25) is None
    assert audit.archived_slice("Uniform", 0) is None
    old = np.arange(3*1584).reshape(3, 1584)
    path = tmp_path/"trace.npz"
    np.savez(path, metric=old)
    for arm, s in (("Off", 0), ("Speckled", 0), ("Speckled", 25)):
        take = audit.archived_slice(arm, s)
        part = old[:, take].copy()
        assert part.shape == (3, 792)
        audit.compare_traces(dict(metric=part), path, take)
        part[1, -1] = -1
        with pytest.raises(ValueError, match="vm439 trace"):
            audit.compare_traces(dict(metric=part), path, take)


def test_replay_covers_last_row_and_tolerates_one_gray_level():
    class Fake:
        def codes(self, images):
            return torch.zeros(len(images), 1, 64, 4, 4)

        def paint(self, code):
            return torch.zeros(len(code), 4, 64, 64)

    images = np.ones(audit.SHAPE, np.uint8)
    assert audit.replay(Fake(), images, images) == (1., 1.)
    images[-1, 3, 0, 0] = 2
    with pytest.raises(ValueError, match="round trip"):
        audit.replay(Fake(), images, images)
