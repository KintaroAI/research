"""Check the decoy seam and exclude the batch tail from experiment time."""
import numpy as np
import pytest

import decoy_inputs as D


def test_full_context_clipped_page_and_alignment_tail():
    pages = D.boards(D.SEED, D.PAGES)
    assert D.SEED == 362 and D.PAGES == 37
    np.testing.assert_array_equal(pages[0], [0, 12, 13, 15, 6, 8, 4, 9, 3, 2, 7, 14, 10, 5, 11, 1])
    D.validate(pages)
    tail = np.broadcast_to(np.arange(31, dtype=np.uint8)[:, None, None], (31, 64, 64))
    future = np.broadcast_to(np.arange(6016, dtype=np.uint8)[:, None, None], (6016, 64, 64))
    frames, data = D.assemble(tail, pages, future)
    assert frames.shape == (6303, 64, 64) and frames.dtype == np.uint8
    np.testing.assert_array_equal(frames[:31], tail, strict=True)
    printed = np.repeat(D.cross_data.render(pages), 7, axis=0)
    np.testing.assert_array_equal(frames[31:287], printed[:-3], strict=True)
    np.testing.assert_array_equal(frames[287:6287], future[:6000], strict=True)
    np.testing.assert_array_equal(frames[6287:], future[6000:], strict=True)
    np.testing.assert_array_equal(data["boards"], pages, strict=True)
    assert (data["prefix"], data["length"], data["padding"]) == (256, 6256, 16)
    assert D.TICKS == (0, 256, 500, 756, 3000, 6000, 6256)
    assert D.TICKS[-1]+31 == len(frames)-16 and D.PADDED % 64 == 0


def test_reject_reused_f_phase_from_training():
    pages = D.boards(D.SEED, D.PAGES)
    pages[-1] = D.F.substitute(D.boards(D.F.SEED, 1)[0], 9)
    with pytest.raises(ValueError, match="Repeated board"):
        D.validate(pages)


def test_small_recording_never_gives_a_worker_an_empty_batch(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "continuation", lambda relative, nearby: ("frames", "metadata"))
    monkeypatch.setattr(D, "prepare", lambda *args: calls.append(args))
    calls = []
    for n in (1, 32):
        D.run(tmp_path, None, None, None, None, n)
    assert [c[3] for c in calls] == [1, 17]
    assert all(c[4:] == ("frames", "metadata", 6272) for c in calls)
