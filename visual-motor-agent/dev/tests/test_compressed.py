"""Round-trip and storage checks for fixed checkpoint pairs."""
import numpy as np
import pytest
import compressed as C


@pytest.mark.parametrize("fmt", C.FORMATS)
@pytest.mark.parametrize("length", (1, 63, 64, 65, 2051))
def test_round_trip_and_padding(fmt, length):
    rng = np.random.default_rng(length)
    old = rng.normal(size=length).astype(np.float32)
    live = old + rng.normal(0, .05, size=length).astype(np.float32)
    packed = C.encode(old, live, fmt)
    decoded = C.decode(packed, live, fmt)
    assert decoded.shape == old.shape and decoded.dtype == old.dtype
    if fmt == "Half":
        assert len(packed) == 2 * len(old)
        np.testing.assert_array_equal(decoded, old.astype(np.float16).astype(np.float32))
    else:
        width = int(fmt[-1])
        assert len(packed) == ((length + 63)//64) * (4 + 8 * width)
        ref = (old - live) if fmt.startswith("Diff") else old
        for offset in range(0, length, 64):
            part = slice(offset, offset+64)
            bound = np.abs(ref[part]).max() / (2**width - 2)
            assert np.abs(decoded[part]-old[part]).max() <= bound + 1e-6
    with pytest.raises(ValueError):
        C.decode(packed[:-1], live, fmt)


def test_nibbles_zeros_and_anchor():
    x = np.array([-7, 7, 0, 1, *([0]*124)], np.float32)
    blank = np.zeros_like(x)
    packed = C.encode(x, blank, "Old4")
    assert packed[8:10] == bytes([0xe0, 0x87])
    assert packed[-32:] == bytes([0x77])*32
    for fmt in C.FORMATS:
        raw = C.encode(x, blank, fmt)
        baseline = C.decode(raw, blank, fmt)
        expected = baseline+1 if fmt.startswith("Diff") else baseline
        np.testing.assert_array_equal(C.decode(raw, blank+1, fmt), expected)
    with pytest.raises(ValueError):
        C.decode(packed[:-1] + bytes([255]), blank, "Old4")
