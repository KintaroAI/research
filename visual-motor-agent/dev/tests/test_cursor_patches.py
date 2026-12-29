"""Synthetic tests only. Do not open cursor histories or checkpoints."""
import numpy as np
import pytest

import cursor_memory_verify as prior
import cursor_patches as patches
import cursor_patches_verify as check


def fixture():
    # Four-frame observations have a detailed arbitrary background and localized changes.
    rng = np.random.default_rng(8)
    x = np.tile(rng.integers(256, size=(2,2,2,1,1,64,64),dtype=np.uint8), (1,1,1,16,4,1,1))
    x[..., 2:10, 3:11] = rng.integers(256, size=(2,2,2,16,4,8,8), dtype=np.uint8)
    return x


@pytest.mark.parametrize("name", patches.ARMS)
def test_roundtrip_and_independent_parser(name, tmp_path):
    raw = fixture()
    ix, slots = patches.reduce(raw, name)
    path = tmp_path / name
    used = patches.save(path, ix, slots)
    k = patches.ARMS[name]
    size = 16 + 4096*k
    assert max(used) <= size
    assert path.stat().st_size == 8*size
    mapping, bank = patches.restore(path, k, n=2)
    np.testing.assert_array_equal(mapping, ix)
    np.testing.assert_array_equal(bank, slots)
    with path.open("rb") as f:
        for i, x in enumerate(raw.reshape(8,16,4,64,64)):
            route, y, length = check.parse(f.read(size), k)
            assert length == used[i]
            if name != "Random":
                assert route.tolist() == prior.allocation(name, x.reshape(16,-1))
            for j in range(k):
                np.testing.assert_array_equal(check.round_mean(x[route == j]), y[j])


def test_literal_bytes_and_order():
    x = np.full((2,4,64,64), 37, np.uint8)
    x[1,1,4:8,8:12] = 122
    x[1,3,60:,60:] = 246
    data, used = patches.packet(np.arange(16,dtype=np.uint8)%2,x)
    masks = np.frombuffer(data,"u1",count=224,offset=4112).reshape(7,32)
    assert masks[4,2] == 4 and masks[6,31] == 128
    assert used == 4112 + 224 + 32
    assert data[4336:4352] == bytes([122])*16 and data[4352:4368] == bytes([246])*16
    np.testing.assert_array_equal(patches.unpack(data,2)[1], x)


def test_corruptions_and_fail_closed():
    check.malformed()
    x = np.random.default_rng(9).integers(256, size=(2,4,64,64), dtype=np.uint8)
    with pytest.raises(ValueError,match="overflow"):
        patches.packet(np.zeros(16,"u1"), x)
    with pytest.raises(ValueError):
        patches.unpack(bytes(4112) + b"\xff"*224 + bytes(8208-4336), 2)


def test_rounding_ties():
    values = np.array([[0,1,254,253],[1,2,255,254]], np.uint8)
    np.testing.assert_array_equal(check.round_mean(values), [0,2,254,254])


def test_centered_distance_and_static_invariance():
    x = np.zeros_like(fixture())
    for j, k in enumerate((1,2,4,5)):
        x[...,k,:,j*8:j*8+8,:] = 255
    expected = patches.addresses(x, "Adaptive")
    np.testing.assert_array_equal(np.flatnonzero(expected[0,0,0] >= 2), [1,2,4,5])
    x[...,32:,:] = np.random.default_rng(19).integers(256, size=(32,64),dtype=np.uint8)
    np.testing.assert_array_equal(patches.addresses(x,"Adaptive"), expected)
    z = np.zeros_like(x)
    z[...,13,:,:,:] = 255
    assert patches.addresses(z,"Adaptive")[0,0,0,13] >= 2
    np.testing.assert_array_equal(np.flatnonzero(patches.addresses(z,"Fixed")[0,0,0] >= 2), [0,1,8,13])


def test_viewer_legend_and_mosaic():
    import cursor_patches_media as pages
    frames = np.zeros((6,2,2,56,64,64),"u1")
    traces = np.zeros((6,2,2,56,4),int)
    traces[...,3] = 4
    traces[:,:,:,4:8,3] = 1
    traces[:,:,:,5:7,0] = 6
    traces[:,:,:,12:16,3] = 3
    rows = dict(frame={k:frames for k in pages.media.NAMES},trace={k:traces for k in pages.media.NAMES},
                maps={k:np.tile(np.arange(16)%s,(6,2,2,1)) for k,s in patches.ARMS.items()},
                scores={k:dict(crowded=dict(complete=[2,144]),spread=dict(complete=[3,144]))
                        for k in patches.ARMS})
    assert pages.chart(rows).image.size == (960,605)
    assert pages.scene(rows,0,0,1,5).image.size == (1280,720)
    page = pages.dashboard(rows)
    assert "4,096 bytes" in page and "FP32" not in page and "00487" in page


def test_stored_synthetic_pixels_and_audit(monkeypatch, tmp_path):
    """Cover serialization, decoding and both time crops using arbitrary patterns."""
    n = 24
    monkeypatch.setattr(patches, "N", n)
    monkeypatch.setattr(prior, "COUNT", n)
    monkeypatch.setattr(prior, "RECORDS", n*4)
    monkeypatch.setattr(patches.prior, "EXAMPLES", tuple(range(6)))
    monkeypatch.setattr(check, "EXAMPLES", tuple(range(6)))
    values = np.tile(fixture(), (n//2,1,1,1,1,1,1))
    for name in ("Full", "Random", "Adaptive"):
        read, lookup = patches.materialize(tmp_path, values, name)
        other, idx = check.verify_arm(tmp_path, name, values.reshape(4*n,16,4,64,64))
        np.testing.assert_array_equal(read, other)
        np.testing.assert_array_equal(lookup, idx)
