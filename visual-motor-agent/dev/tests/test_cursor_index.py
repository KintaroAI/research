"""V489 synthetic codec and accounting checks. No recorded clips or checkpoints."""
import numpy as np
import pytest

import cursor_index as study
import cursor_index_codec as codec
import cursor_index_verify as check


def synthetic():
    x = np.full((64, 64, 64), 37, np.uint8)
    for j,k in ((2, 1), (25, 2), (11, 4)):
        y, z = 17+8*(j//6), 9+8*(j%6)
        x[:, y:y+7, z:z+7] = study.templates()[k].reshape(7, 7)
    x[:, 4:12, 8:56] = 48
    for t in range(64):
        a = 8+10*((t//2)%5)
        x[t, 4:12, a:a+8] = 225
    x[[1, 2, 14, 43, 44, 62, 63], :4, 8:56] = 255
    x[[1, 63], 60:64, :4] = 2
    return x


@pytest.mark.parametrize("arm", codec.ARMS)
def test_sparse(arm):
    x = synthetic()
    payload = codec.encode(x, arm)
    decoded, clocks, parts = check.parse(payload, arm)
    assert sum(parts.values()) == len(payload)
    np.testing.assert_array_equal(decoded, x)
    np.testing.assert_array_equal(codec.decode(payload, arm), x)
    archive = codec.bundle([payload, payload])
    assert len(archive) == 2*len(payload)+12
    np.testing.assert_array_equal(codec.bounds(archive, 2), [12, 12+len(payload), len(archive)])
    rng = np.random.default_rng(50)
    for t in (*range(64), 0, 1, 62, 63):
        ids = tuple(sorted(rng.choice(256, 12, replace=False).tolist()))
        for group in ((240,), (3, 4, 5), (0, 255), study.LAMPS, ids):
            pieces = [check.tile(x, t, j) for j in group]
            expected = check.cost(arm, len(payload), clocks, x, t, group, pieces)
            assert codec.query(archive, arm, t%2, t, group) == (b"".join(pieces), expected)


@pytest.mark.parametrize("arm", ("Index", "Stream"))
def test_dense_extreme(arm):
    x = np.random.default_rng(4).integers(256, size=(64, 64, 64), dtype="u1")
    raw = codec.encode(x, arm)
    assert len(raw) > x.nbytes
    np.testing.assert_array_equal(codec.decode(raw, arm), x)
    np.testing.assert_array_equal(check.parse(raw, arm)[0], x)
    r, _ = codec.query(codec.bundle([raw]), arm, 0, 63, (255,))
    assert r == x[-1, -4:, -4:].tobytes()


def test_static_and_no_warm_cache():
    x = np.zeros((64, 64, 64), np.uint8)
    raw = codec.encode(x, "Index")
    assert len(raw) == 512+16
    data = codec.bundle([raw])
    for _ in range(2):
        assert codec.query(data, "Index", 0, 47, (220,)) == (bytes(16), 8+2+16)
        assert codec.query(data, "Index", 0, 0, (1, 2, 3)) == (bytes(48), 8+6+16)
    x[10:12, :4, :4] = 90
    index, stream = (codec.encode(x, a) for a in ("Index", "Stream"))
    assert len(index) == len(stream)+2 == 512+9+32
    assert codec.query(codec.bundle([index]), "Index", 0, 10, (0,)) == (bytes([90])*16, 31)


def test_reject_corruption_and_illegal_requests():
    check.malformed()
    data = codec.bundle([codec.encode(synthetic(), "Index")])
    for t, ids in ((-1, (0,)), (64, (5,)), (1, (4, 4)), (2, (256,)), (3, (9, 1))):
        with pytest.raises(ValueError):
            codec.query(data, "Index", 0, t, ids)
    for bad in (data[:-1], data+b"\0", bytes(4)+data[4:]):
        with pytest.raises(ValueError):
            codec.bounds(bad, 1)
        with pytest.raises(ValueError):
            list(check.split(bad, 1))


@pytest.mark.parametrize("arm", codec.ARMS)
def test_late_answers(arm):
    x = np.stack([synthetic()]*4)
    x[:, 18:22, 48, 0] = 7
    labels = study.memory.read_frames(x)
    raw = [codec.encode(clip, arm) for clip in x]
    requests = [study.questions(i) for i in range(4)]
    assert requests == [check.requests(i) for i in range(4)]
    a, counts, _ = study.lookup(codec.bundle(raw), arm, requests)
    for i in range(4):
        check.inspect_one(raw[i], arm, i, x[i], a[i], counts[i])
    assert sum(study.check_late(a, requests, labels, x[:, :, 0, 8] == 255)["commands"]) == 4
    bad = a[0].copy()
    bad[12] ^= 1
    with pytest.raises(ValueError):
        check.inspect_one(raw[0], arm, 0, x[0], bad, counts[0])
    with pytest.raises(ValueError):
        check.inspect_one(raw[0], arm, 0, x[0], a[0], counts[0]+1)


def test_schedules_and_packing(monkeypatch):
    monkeypatch.setattr(study.memory, "N", 1)
    x = synthetic()
    x[:, :4] = 0
    frames = np.pad(x, ((0, 4), (0, 0), (0, 0)), mode="edge")
    frames = np.tile(frames, (1, 2, 1, 1, 1))
    active = np.zeros((1, 68), bool)
    active[0, [8, 9, 14, 15, 62, 63]] = True
    frames[:, :, active[0], :4, 8:56] = 255
    clips = study.histories(frames, 0)
    target = study.memory.read_frames(frames[:, :, 8:64])
    archive = codec.bundle([codec.encode(r, "Index") for r in clips])
    a, _ = study.timeline(archive, 4)
    result = study.scan_stats(a, target, active, 2)
    assert result == check.scan_stats(a, clips, active)
    assert result["aligned"]["intact"] == result["shifted"]["intact"] == 6
    assert result["aligned"]["false"] == 0


def test_cost_criteria():
    sizes = {a: np.full(40, 55) for a in codec.ARMS}
    touches = {a: np.full((40, 12), 60) for a in codec.ARMS}
    sizes["Index"][:] = 46
    touches["Index"][:] = 59
    for kind in ("pass", "point", "storage"):
        if kind == "point":
            touches["Index"][:, :8] = 60
        if kind == "storage":
            sizes["Index"][0] = 47
            touches["Index"][:] = 59
        result = study.compare(sizes, touches)
        trial, passed = check.assess(sizes, touches)
        assert trial == result
        assert passed == (kind == "pass")


def test_all_records_on_small_synthetic_archive(monkeypatch, tmp_path):
    monkeypatch.setattr(study, "N", 24)
    monkeypatch.setattr(check, "N", 24)
    monkeypatch.setattr(study.memory, "N", 6)
    x = synthetic()
    x[:, :4] = 18
    padded = np.pad(x, ((0, 4), (0, 0), (0, 0)), mode="edge")
    frames = np.tile(padded, (6, 2, 1, 1, 1))
    active = np.zeros((6, 68), bool)
    active[:, [11, 12, 15, 16, 55, 56, 62, 63]] = True
    frames[:, :, active[0], :4, 8:56] = 255
    clips = study.histories(frames, 0)
    target = study.memory.read_frames(frames[:, :, 8:64])
    fields = study.memory.read_frames(clips)
    expected = check.late_stats(fields, active)
    requests = [study.questions(i) for i in range(24)]
    for a in codec.ARMS:
        study.build(tmp_path, a, clips)
        record, lengths, reads = study.trial(tmp_path, a, clips, target, active, 2, requests)
        n, r = check.metrics(tmp_path, a, record, clips, fields, expected, active)
        np.testing.assert_array_equal(lengths, n)
        np.testing.assert_array_equal(reads, r)
    import cursor_index_media as media
    ex = media.example((tmp_path / "Index.bin").read_bytes(), 0, clips[0], [1, 2, 3, 4])
    for t in (0, 55):
        page = media.scene(ex, "Paired", 0, t)
        assert page.image.size == (1280, 720)
