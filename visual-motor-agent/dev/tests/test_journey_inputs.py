"""Task 00366. The F tail supplies context until all 32 frames are new."""
import numpy as np
import pytest

import journey_inputs as J


def source():
    # One byte per image makes every boundary test independent of real archives.
    arrival = np.arange(31+J.JOIN+32, dtype=np.uint8)
    returns = np.arange(31+48000, dtype=np.uint8)
    returns[:31] = 255
    order = np.tile(np.array([4, 0, 1, 2, 3, 5], np.uint8), 10)
    lengths = np.full(60, 800, np.int64)
    metadata = dict(order=order, lengths=lengths, labels=np.repeat(order, lengths),
                    success=np.arange(48000) % 4800 == 1)
    return arrival, returns, metadata


def test_visit_labels_exclude_context_and_tail():
    a, b, visits = source()
    f, m = J.assemble(a, b, visits)
    assert (m["length"], m["join"], m["padding"]) == (52596, 4596, 12)
    assert J.TICKS == (0, 500, 3000, 4096, 4596, 6000, 12000, 24000, 28000, 32000,
                       36000, 40000, 44000, 48000, 52000, 52596)
    assert len(f) == 52639 and len(m["labels"]) == len(m["success"]) == J.LENGTH
    assert m["order"][:3].tolist() == [6, 5, 4]
    assert m["lengths"][:3].tolist() == [4096, 500, 800]
    np.testing.assert_array_equal(np.bincount(m["labels"]), [8000]*5+[8500, 4096])
    assert not m["success"][:J.JOIN].any()
    np.testing.assert_array_equal(m["success"][J.JOIN:], visits["success"], strict=True)
    np.testing.assert_array_equal(f[-13:], np.repeat(b[-1:], 13), strict=True)


def test_no_lookahead_or_previous_circuit_context_at_join():
    a, b, visits = source()
    f, _ = J.assemble(a, b, visits)
    windows = np.lib.stride_tricks.sliding_window_view(f, 32)[:J.LENGTH]
    np.testing.assert_array_equal(windows[J.JOIN-1], a[J.JOIN-1:31+J.JOIN])
    for n in range(1, 33):
        start = J.JOIN+n-1
        expected = np.concatenate((a[start:31+J.JOIN], b[31:31+n]))
        np.testing.assert_array_equal(windows[start], expected)
    np.testing.assert_array_equal(windows[-1], b[-32:])
    a[31+J.JOIN:] ^= 255
    b[:31] ^= 255
    np.testing.assert_array_equal(J.assemble(a, b, visits)[0], f)


def test_no_extra_observations_in_loss_or_targets():
    f, _ = J.assemble(*source())
    # Each decision consumes six four-frame history codes, then two target
    # codes. The target uses exactly the eight frames ending on this tick.
    clips = np.lib.stride_tricks.sliding_window_view(f, 4)
    for end in (1, 4096, 4596, 4597, 4604, 4605, 4627, 4628, J.LENGTH):
        codes = clips[end-1+4*np.arange(8)]
        np.testing.assert_array_equal(codes[:6].ravel(), f[end-1:end+23])
        np.testing.assert_array_equal(codes[6:].ravel(), f[end+23:end+31])
        assert end+31 <= len(f)-12


def test_reject_missing_boundary_frame():
    a, b, visits = source()
    with pytest.raises(ValueError, match="Invalid source"):
        J.assemble(a, b[1:], visits)
