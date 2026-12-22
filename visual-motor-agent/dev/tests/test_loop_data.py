import numpy as np
import pytest

import loop_data as L


def test_original_windows_in_source_order(monkeypatch):
    assert L.COUNTS == dict(A=12000, D=12000, O=6000, R=12000, N=24000)
    assert L.KINDS == ("A", "D", "O", "Discs", "R", "N")
    monkeypatch.setattr(L.P.X, "render", lambda ids: ids)
    for kind in ("A", "D", "O"):
        for x, ref in zip(L.train(kind), L.P.train(kind), strict=True):
            np.testing.assert_array_equal(x, ref, strict=True)
    monkeypatch.setattr(L.P.cross_discs, "cases",
                        lambda: (np.arange(1024)[:, None], -np.arange(1024)[:, None]))
    for kind in ("A", "D", "O", "Discs"):
        batches = list(L.test(kind))
        assert all(0 < len(h) == len(y) <= 64 for h, y in batches)
        for parts, ref in zip(zip(*batches), L.P.test(kind), strict=True):
            np.testing.assert_array_equal(np.concatenate(parts), ref, strict=True)
    for kind in ("new", "Discs"):
        with pytest.raises(ValueError):
            next(L.train(kind))
    with pytest.raises(ValueError):
        next(L.test("new"))


def check_episodes(episodes, kind, gap):
    assert episodes.shape[1:] == (4*(gap+5), 16)
    assert episodes.dtype == np.uint8
    clips = episodes[:, ::4]
    assert np.all(episodes == clips.repeat(4, axis=1))
    assert np.all(clips[:, 0] == (4 if kind == "R" else 5))
    u, v = clips[:, 1], clips[:, 2]
    assert (u < 4).all() and (v < 4).all()
    assert np.all(u[::2] == v[1::2]) and np.all(v[::2] == u[1::2])
    diff = (v.astype(int)-u) % 4
    assert np.isin(diff, [1, 3]).all()
    distractors = clips[:, 3:-2]
    assert np.isin(distractors, [6, 7, 8, 9, 10, 11, 14, 15]).all()
    assert np.all(distractors[::2] == distractors[1::2])
    assert not np.isin(clips[:, :-2], [12, 13]).any()
    expected = np.where(diff == (1 if kind == "R" else 3), 12, 13)
    assert np.all(episodes[:, -8:] == expected[:, None])
    assert np.all(expected[::2] != expected[1::2])
    # At each spatial position, either cue alone admits both answers.
    for cue in (u, v):
        for glyph in range(4):
            for label in (12, 13):
                assert ((cue == glyph) & (expected == label)).any(axis=0).all()


def test_all_train_episodes_and_gaps(monkeypatch):
    monkeypatch.setattr(L, "render", lambda ids: ids)
    for kind, per_gap in (("R", 3000), ("N", 6000)):
        batches = iter(L.train(kind))
        for gap in (3, 4, 6, 8):
            chunks = []
            for start in range(0, per_gap, 64):
                batch = next(batches)
                assert len(batch) == min(64, per_gap-start)
                chunks.append(batch)
            check_episodes(np.concatenate(chunks), kind, gap)
        assert next(batches, None) is None


def test_shared_open_cues_context_and_reversal(monkeypatch):
    monkeypatch.setattr(L, "render", lambda ids: ids)
    assert L.GAPS == (3, 4, 6, 8, 12, 16) and L.ROWS == 256
    r, n = L.test("R"), L.test("N")
    for gap in L.GAPS:
        pairs = []
        for _ in range(4):
            (h, y), (other, reverse) = next(r), next(n)
            assert h.shape == (64, 4*(3+gap), 16)
            assert y.shape == (64, 8, 16)
            assert (h[:, :4] != other[:, :4]).all()
            assert (h[:, 4:] == other[:, 4:]).all()
            assert (y + reverse == 25).all()
            if gap >= 6:
                assert (h[::2, -24:] == h[1::2, -24:]).all()
            if gap >= 4:
                assert (h[:, -24:] == other[:, -24:]).all()
            pairs.append((np.concatenate([h, y], 1), np.concatenate([other, reverse], 1)))
        for chunks, kind in zip(zip(*pairs), ("R", "N"), strict=True):
            check_episodes(np.concatenate(chunks), kind, gap)
    assert next(r, None) is None and next(n, None) is None


def test_rasterization_and_training_isolation(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("Unexpected old episode or exam")

    for f in ("exam", "grid", "episode", "frames"):
        monkeypatch.setattr(L.P.X, f, blocked)
    monkeypatch.setattr(L.P, "test", blocked)
    for kind in L.COUNTS:
        batch = next(L.train(kind))
        assert batch.shape == (64, 32, 64, 64)
        assert batch.flags.c_contiguous and batch.dtype == np.uint8
        np.testing.assert_array_equal(batch, next(L.train(kind)), strict=True)
    for kind in ("R", "N"):
        h, y = next(L.test(kind))
        assert h.shape == (64, 24, 64, 64) and y.shape == (64, 8, 64, 64)
        assert h.dtype == y.dtype == np.uint8 and h.flags.c_contiguous and y.flags.c_contiguous
        ids = L._clips(kind, 3, True)[:64]
        expected = L.P.X.render(ids.repeat(4, axis=1))
        np.testing.assert_array_equal(np.concatenate([h, y], 1), expected, strict=True)


def test_disjoint_cues_and_collision(monkeypatch):
    L.disjoint()
    original = L._clips

    def collision(kind, gap, held_out):
        pages = original(kind, gap, held_out)
        if held_out:
            pages[0, 1] = original("N", 6, False)[10, 2]
        return pages

    monkeypatch.setattr(L, "_clips", collision)
    with pytest.raises(ValueError, match="Overlapping"):
        L.disjoint()
