"""Check both seams of the longer disturbance and exclude the batch tail from experiment time."""
import numpy as np
import pytest

import shuffles_inputs as D


def test_full_context_clipped_page_and_alignment_tail():
    pages = D.boards(D.SEED, D.PAGES)
    assert D.SEED == 365 and D.PAGES == 586
    assert D.ARMS == ("Immediate", "Agreement")
    np.testing.assert_array_equal(pages[0], [14, 6, 9, 3, 15, 2, 12, 11, 8, 0, 10, 5, 4, 7, 1, 13])
    D.validate(pages)
    tail = np.broadcast_to(np.arange(31, dtype=np.uint8)[:, None, None], (31, 64, 64))
    future = np.broadcast_to(np.arange(6016, dtype=np.uint8)[:, None, None], (6016, 64, 64))
    frames, data = D.assemble(tail, pages, future)
    assert frames.shape == (10143, 64, 64) and frames.dtype == np.uint8
    np.testing.assert_array_equal(frames[:31], tail, strict=True)
    printed = np.repeat(D.cross_data.render(pages), 7, axis=0)
    np.testing.assert_array_equal(frames[31:4127], printed[:-6], strict=True)
    np.testing.assert_array_equal(frames[4127:10127], future[:6000], strict=True)
    np.testing.assert_array_equal(frames[10127:], future[6000:], strict=True)
    np.testing.assert_array_equal(data["boards"], pages, strict=True)
    assert (data["prefix"], data["length"], data["padding"]) == (4096, 10096, 16)
    assert D.TICKS == (0, 500, 3000, 4096, 4596, 6000, 7096, 10096)
    assert D.TICKS[-1]+31 == len(frames)-16 and D.PADDED % 64 == 0


@pytest.mark.parametrize("seed", [362, 365])
def test_reject_reused_page_from_shorter_or_current_disturbance(seed):
    pages = D.boards(D.SEED, D.PAGES)
    pages[-1] = D.boards(seed, 1)[0]
    with pytest.raises(ValueError, match="Repeated board"):
        D.validate(pages)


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
    assert [c[3] for c in calls] == [1, 27]
    assert all(c[4:] == ("frames", "metadata", 10112) for c in calls)
